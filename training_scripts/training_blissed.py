import os, sys
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["TF_USE_LEGACY_KERAS"]="1"
import json
import argparse
import random
import numpy as np
from tensorflow.keras.models import load_model
import h5py
import copy
from importlib.metadata import version
from dataset_iterator.datasetIO import MemoryIO
from dataset_iterator import extract_tile_random_zoom_function
from dataset_iterator.utils import transpose_list, is_list, is_keras_3, get_tf_version, is_dict
from dataset_iterator.helpers import get_channel_number
from blissed.datasets import get_center_scale
from blissed.datasets.noise_estimation import estimate_dark_noise, read_dataset_images
from blissed.training import train_denoiser, get_train_iterator, get_collapse_test_iterator
from blissed.datasets.evaluation import get_eval_iterator, evaluate_model, get_scaling_fun
from blissed.models import get_dnet, get_dnet_multiframe, get_convolution, BlindDenoiser
from blissed.models.dnet_n2n import get_dnet_n2n
from training_core import open_config_file, get_iterator, should_load_dataset_in_shm, check_requirements, \
    compare_versions, print_requirement_error

__VERSION__ = '1.0.3'
__REQUIRES__ = ["dataset_iterator>=0.5.1", "BliSSeD>=0.0.1" ]

parser = argparse.ArgumentParser()
parser.add_argument("config_dir", type=str, help="directory containing the configuration file")
parser.add_argument("--model_idx", type=int, help="index of model")
parser.add_argument("--export_only", action="store_true", help="skip model training, only export")
parser.add_argument("--train_only", action="store_true", help="train but no export")
parser.add_argument("--test_data_augmentation", action="store_true", help="generate and store example of augmented data")
parser.add_argument("--test_predict", action="store_true", help="make predictions on evaluation dataset")
parser.add_argument("--compute_metrics", action="store_true", help="compute loss")
parser.add_argument("--export_dir", type=str, help="directory to export saved model to")
parser.add_argument("--n_epochs", type=int, help="number of training epochs")
parser.add_argument("--step_number", type=int, help="number of training steps per epoch")
parser.add_argument("--learning_rate", type=float, help="initial learning rate for training")
parser.add_argument("--min_learning_rate", type=float, help="minimal learning rate for training")
parser.add_argument("--min_script_version", type=str, help="minimal script version")

if __name__ == "__main__":
    args = parser.parse_args()
    # check script version and requirements:
    if not check_requirements(__REQUIRES__):
        sys.exit(1)
    if args.min_script_version:
        if compare_versions(__VERSION__, args.min_script_version) < 0:
            print(f"script version is out-of-date: {__VERSION__} minimal version: {args.min_script_version}",
                  flush=True)
            print_requirement_error()
            sys.exit(1)
    print(  f"Script version: {__VERSION__}; dataset_iterator version: {version('dataset_iterator')}; BliSSeD version: {version('BliSSeD')}")

    # get parameters
    CONFIG = open_config_file(args.config_dir, args.test_data_augmentation or args.test_predict)
    t_p = CONFIG["training_parameters"]
    MODEL_NAME = t_p["model_name"] + (f"_{args.model_idx}" if args.model_idx is not None else "")
    WEIGHT_PATH = os.path.join(args.config_dir, MODEL_NAME + ".h5")
    LOAD_WEIGHT_PATH = t_p["load_model_file"] if len(t_p.get("load_model_file", "")) > 0 else None
    LOG_PATH = os.path.join(args.config_dir, MODEL_NAME)
    SAVED_MODEL_PATH = os.path.join(args.export_dir if args.export_dir is not None else args.config_dir, MODEL_NAME)
    SCALING_FILE = os.path.join(args.config_dir, f"{MODEL_NAME}.scaling_parameters.json")
    N_EPOCHS = args.n_epochs if args.n_epochs is not None else t_p.get("n_epochs", 800)
    STEP_NUMBER = args.step_number if args.step_number is not None else t_p.get("step_number", 200)
    LR = args.learning_rate if args.learning_rate is not None else t_p.get("learning_rate", 2e-4)
    MIN_LR = args.min_learning_rate if args.min_learning_rate is not None else t_p.get("min_learning_rate", 1e-6)
    EPSILON_RANGE = t_p.get("epsilon_range", [0.1, 0.2])
    EPSILON_RANGE = [max(EPSILON_RANGE), min(EPSILON_RANGE)]
    WORKERS = min(os.cpu_count(), t_p.get("multiprocessing_workers", 1))
    SHUFFLE = not (args.test_data_augmentation or args.test_predict)
    START_EPOCH = t_p.get("start_epoch", 0)
    DENOISING_PARAMETERS = CONFIG.get("denoising_parameters", {})
    MOVIE_TRAINING = DENOISING_PARAMETERS["denoising_mode"] == "MOVIE"
    RENOISE_TRAINING = DENOISING_PARAMETERS["denoising_mode"] == "RENOISE"
    TRAINING_MODE = (1 if DENOISING_PARAMETERS["mask_nnet"] else 2) if RENOISE_TRAINING else (3 if MOVIE_TRAINING else 0)
    NOISE_CORRELATION_RANGE = DENOISING_PARAMETERS.get("noise_correlation_range", None)
    NOISE_CORRELATION_KERNEL = DENOISING_PARAMETERS.get("noise_correlation_kernel", None)
    if NOISE_CORRELATION_KERNEL is not None:
        NOISE_CORRELATION_KERNEL = np.array(NOISE_CORRELATION_KERNEL)
    if NOISE_CORRELATION_RANGE == 0 or (is_list(NOISE_CORRELATION_RANGE) and np.all([n==0 for n in NOISE_CORRELATION_RANGE])):
        NOISE_CORRELATION_RANGE = None
    PSF = DENOISING_PARAMETERS.get("psf", None)
    print(f"configuration file found. ")
    NOISE_AC_ANALYTIC = DENOISING_PARAMETERS.get("noise_ac_analytic", False)
    NOISE_AC_FULL_LAGS = DENOISING_PARAMETERS.get("noise_ac_full_lags", False)
    NOISE_KERNEL_UNIT_ENERGY = DENOISING_PARAMETERS.get("noise_kernel_unit_energy", False)
    NOISE_AC_DARK_CORRECTION = DENOISING_PARAMETERS.get("noise_ac_dark_correction", False)
    NOISE_CLEAN_MODE = DENOISING_PARAMETERS.get("noise_clean_mode", "none").lower()  # none | band | flat
    NOISE_BAND_CUTOFF = float(DENOISING_PARAMETERS.get("noise_band_cutoff", 0.))  # fraction of Nyquist; <= 0: from the PSF optics
    if NOISE_CLEAN_MODE == "band" and NOISE_BAND_CUTOFF <= 0 and is_dict(PSF) and all(k in PSF for k in ["dxy", "wvl", "NA"]):
        NOISE_BAND_CUTOFF = 4. * PSF["NA"] * PSF["dxy"] / PSF["wvl"]  # optical cutoff 2NA/wvl divided by Nyquist 1/(2 dxy)
    NOISE_CLEAN_RAMP = DENOISING_PARAMETERS.get("noise_clean_ramp", None)  # [start_epoch, end_epoch]
    if NOISE_CLEAN_RAMP is not None:  # epochs -> optimizer steps of this run
        NOISE_CLEAN_RAMP = [max(0, int(e) - START_EPOCH) * STEP_NUMBER for e in NOISE_CLEAN_RAMP]
    print(f"Deconvolution: {'disabled' if PSF is None else ((PSF.get('kind', 'trainable psf' if 'initial_sigma' in PSF else 'GL model')) if is_dict(PSF) else ('kernel' if is_list(PSF) else ('gaussian' if PSF>0 else 'trainable gaussian')))}")
    if NOISE_CORRELATION_KERNEL is None:
        print(f"Noise Correlation Range: {'No correlation' if NOISE_CORRELATION_RANGE is None else NOISE_CORRELATION_RANGE}")
        if NOISE_CORRELATION_RANGE is not None:
            print(f"Noise autocorrelation fit: analytic={NOISE_AC_ANALYTIC} full_lags={NOISE_AC_FULL_LAGS} unit_energy={NOISE_KERNEL_UNIT_ENERGY} dark_correction={NOISE_AC_DARK_CORRECTION} signal_free={NOISE_CLEAN_MODE}" + (f" band_cutoff={NOISE_BAND_CUTOFF:.3f}" if NOISE_CLEAN_MODE == "band" else "") + (f" ramp_steps={NOISE_CLEAN_RAMP}" if NOISE_CLEAN_MODE != "none" else ""))
    else:
        print(f"Constant Noise Correlation: {NOISE_CORRELATION_KERNEL.shape}")
    def weighted_avg(a_b_count):
        if len(a_b_count) == 0:
            return None
        elif len(a_b_count) == 1:
            return a_b_count[0][0], a_b_count[0][1]
        else:
            a_b_count = np.array(a_b_count)
            a_b_count[:, 2] = a_b_count[:, 2] / np.sum(a_b_count[:, 2])
            a_b_count[:, :2] = a_b_count[:, :2] * a_b_count[:, 2:]
            a_b_count = np.sum(a_b_count, axis=0)
            return a_b_count[0] / a_b_count[2], a_b_count[1] / a_b_count[2]

    def get_dataset_channel_number(config):
        n_channels = None
        for ds_conf in config["dataset_list"]:
            n_c = get_channel_number(ds_conf["path"], ds_conf.get("channel_name", "raw"), ds_conf.get("keyword", None), n_spatial_dims=2)
            if n_channels is None:
                n_channels = n_c
            elif n_channels != n_c:
                raise ValueError(f"at least two dataset have channel number that differ: {n_channels} vs {n_c}")
        return n_channels

    def get_dataset_center_scale(config, dataset_type="TRAIN"):
        if (args.test_predict or args.test_data_augmentation or args.compute_metrics) and os.path.isfile(SCALING_FILE):
            with open(SCALING_FILE, 'r') as f:
                scale_s = f.read()
                scale = json.loads(scale_s)
                return [scale["center"], scale["scale"]]
        scaling_parameters = config["dataset_parameters"].get("scaling_parameters", {"mode":"MODE_PERCENTILE", "percentile":99})
        if scaling_parameters["mode"]=="CONSTANT":
            return [scaling_parameters["center"], scaling_parameters["scale"]]
        elif scaling_parameters["mode"]=="MODE_PERCENTILE":
            mode_percentile_count = []
            percentile = scaling_parameters.get("percentile", 99)
            for ds_conf in config["dataset_list"]:
                if ds_conf.get("type", "TRAIN") == dataset_type:
                    mode_percentile_count.append(get_center_scale(ds_conf["path"], ds_conf.get("channel_name", "raw"), ds_conf.get("keyword", None), method="mode-percentile", percentile=percentile, return_count=True))
            return weighted_avg(mode_percentile_count)
        elif scaling_parameters["mode"]=="MEAN_SD":
            center_scale_count = []
            for ds_conf in config["dataset_list"]:
                if ds_conf.get("type", "TRAIN") == dataset_type:
                    center_scale_count.append(get_center_scale(ds_conf["path"], ds_conf.get("channel_name", "raw"), ds_conf.get("keyword", None), method="mean-sd", return_count=True))
            return weighted_avg(center_scale_count)
        else:
            raise ValueError(f"Invalid scaling mode: {scaling_parameters['mode']}")

    def init_iterator(ds_kwargs, step_number, dataset=None, dataset_type="TRAIN", **kwargs):
        if dataset is None:
            dataset = ds_kwargs["path"]
            memory_persistent = WORKERS > 1 and not (args.test_data_augmentation or args.test_predict) and should_load_dataset_in_shm(dataset, mode=ds_kwargs.get("shared_memory", "auto"))
        else:
            memory_persistent = isinstance(dataset, MemoryIO)
        channel_name = ds_kwargs.get("channel_name", "raw")
        group_keyword = ds_kwargs.get("keyword", None)
        n_frames = 1 if MOVIE_TRAINING and not args.test_predict else CONFIG["model_architecture"].get("n_frames", 0)
        center_scale = kwargs["center_scale"]
        if dataset_type == "TRAIN":
            rnd = not (args.test_data_augmentation and CONFIG.get("test_data_augmentation_parameters", {}).get( "constant_view", False) or args.test_predict)
            #print(f"aug rnd: {rnd} ")
            batch_size = ds_kwargs["batch_size"]
            tiling_parameters = ds_kwargs["tiling_parameters"]
            tiling_parameters["augmentation_rotate"] = NOISE_CORRELATION_RANGE is None and NOISE_CORRELATION_KERNEL is None
            tiling_parameters["perform_augmentation"] = rnd
            tiling_parameters["random_stride"] = rnd
            tiling_parameters["zoom_range"] = [1, 1]
            tiling_parameters["aspect_ratio_range"] = [1, 1]
            tiling_parameters["zoom_probability"] = 0
            extract_tiles_fun = extract_tile_random_zoom_function(**tiling_parameters)
            train_iterator = get_train_iterator(dataset, extract_tiles_fun=extract_tiles_fun,
                                                channel_keyword=channel_name, train_group_keyword=group_keyword,
                                                center_scale=center_scale,
                                                n_frames=n_frames,
                                                next_frame=not MOVIE_TRAINING,
                                                mask=not args.test_predict and not MOVIE_TRAINING, #TRAINING_MODE < 2 and not args.test_predict,
                                                mask_xaxis_radius = NOISE_CORRELATION_RANGE if not RENOISE_TRAINING and not MOVIE_TRAINING else 0,
                                                step_number=step_number, batch_size=batch_size, memory_persistent=memory_persistent, shuffle=kwargs.get("shuffle", True))
            if RENOISE_TRAINING and (not args.test_predict or args.test_data_augmentation):
                collapse_test_iterator = get_collapse_test_iterator(dataset, channel_keyword=channel_name, step_number=2, group_keyword=group_keyword, n_frames=n_frames)
                return train_iterator, collapse_test_iterator
            else:
                return train_iterator

        elif dataset_type == "EVAL":
            contraction_factor = get_contraction_factor()
            return get_eval_iterator(dataset, noisy_channel=channel_name, group_keyword=group_keyword, n_frames=n_frames, contraction_factor=contraction_factor, memory_persistent=memory_persistent)


    def get_contraction_factor():  # spatial size multiple required by dnet: 2 ** number of downsamplings
        if CONFIG["model_architecture"]["architecture_type"] == "UNetMultiFrame":
            return 2 ** len(CONFIG["model_architecture"]["encoder_settings"])
        return 2 ** CONFIG["model_architecture"].get("n_downsampling", 3)

    def get_estimated_dark_noise_sigma(camera_offset, scale, fallback):
        """initial dark noise sigma (normalized units) from the photon transfer curve of the TRAIN datasets (raw values).
        camera_offset None (unknown): half the noise standard deviation of the darkest patches (bounds: 0 to that noise)"""
        images = [read_dataset_images(ds_conf["path"], ds_conf.get("channel_name", "raw"), ds_conf.get("keyword", None), max_images=20) for ds_conf in CONFIG["dataset_list"] if ds_conf.get("type", "TRAIN") == "TRAIN" and isinstance(ds_conf.get("path", None), str)]
        if len(images) == 0:
            print(f"Dark noise estimation: no TRAIN dataset file, using Dark Noise Sigma = {fallback}", flush=True)
            return fallback
        res = estimate_dark_noise(images, offset=camera_offset)
        sigma = res["sigma"] / scale
        fit_desc = f"photon transfer curve V = slope * mean + intercept on 8x8 patches, patch means {res['mean_range'][0]:.1f}-{res['mean_range'][1]:.1f}: slope (gain) = {res['slope']:.3f}"
        if camera_offset is None:
            print(f"Dark noise estimation (camera offset unknown; {fit_desc}): noise variance of the darkest patches = {res['variance_darkest']:.2f}, "
                  f"read noise sigma between 0 and {res['sigma_high']:.2f} raw units, starting value = half = {res['sigma']:.2f} raw units = {sigma:.4f} normalized units (scale {scale:.2f})", flush=True)
        else:
            print(f"Dark noise estimation ({fit_desc}): read noise variance at camera offset {camera_offset} = {res['variance_at_offset']:.2f}, "
                  f"read noise sigma = {res['sigma']:.2f} raw units ({res['sigma_low']:.2f} - {res['sigma_high']:.2f} for offset -/+ 2) = {sigma:.4f} normalized units (scale {scale:.2f})", flush=True)
        if sigma <= 0:
            print(f"Dark noise estimation: estimated read noise variance <= 0 (camera offset too low?), using Dark Noise Sigma = {fallback}", flush=True)
            return fallback
        return sigma

    def init_model():
        arch_args = copy.deepcopy(CONFIG["model_architecture"])
        n_frames = arch_args.pop("n_frames", 0)
        if CHANNEL_NUMBER>1 and n_frames > 0 :
            raise ValueError("multiple frame is incompatible with multichannel dataset")
        n_components = arch_args.pop("n_components", 3 if RENOISE_TRAINING else 1)
        dark_noise_sigma = arch_args.pop("dark_noise_sigma", 0)
        dark_noise_estimate = arch_args.pop("dark_noise_estimate", False)
        camera_offset = arch_args.pop("camera_offset", None) # None: unknown offset
        if dark_noise_estimate and not args.export_only and not args.test_predict and not args.test_data_augmentation and not args.compute_metrics:
            dark_noise_sigma = get_estimated_dark_noise_sigma(camera_offset, CENTER_SCALE[1], dark_noise_sigma)
        arch_type = arch_args.pop("architecture_type", "unetmultiframe").lower()
        nnet_args = arch_args.pop("nnet_parameters", {})
        defocus_planes = int(PSF.get("defocus_planes", 1)) if is_dict(PSF) else 1  # Gibson-Lanni defocus per spot: the plane logits are a second output of dnet
        assert defocus_planes == 1 or arch_type == "unetmultiframe", "defocus planes (defocus per spot) require architecture_type unetmultiframe"
        if arch_type=="unetmultiframe":
            arch_args.pop("l2_reg", 0)
            dnet = get_dnet_multiframe(n_channels=CHANNEL_NUMBER if CHANNEL_NUMBER>1 else 2 * n_frames + 1, aux_output_channels=defocus_planes if defocus_planes > 1 else 0, **arch_args)
            dnet_rev = None if not MOVIE_TRAINING else get_dnet_multiframe(n_channels=CHANNEL_NUMBER if CHANNEL_NUMBER > 1 else 2 * n_frames + 1, name="dnet_multiframe_rev", **arch_args)
        elif arch_type=="unet":
            n_filters = arch_args.get("filters", 96)
            depth = arch_args.get("n_downsampling", 3)
            skip = arch_args.get("skip_connection_mode", "NORMAL").lower()
            n_conv1x1 = arch_args.get("n_tail_conv", 2)
            dnet = get_dnet(n_filters=n_filters, depth = depth, skip_sg = skip=="stop_gradient", skip_omit=[0] if skip=="omit" else None, n_conv1x1=n_conv1x1, input_channels=CHANNEL_NUMBER if CHANNEL_NUMBER>1 else 2 * n_frames + 1)
            dnet_rev = None if not MOVIE_TRAINING else get_dnet(n_filters=n_filters, depth=depth, skip_sg=skip == "stop_gradient", skip_omit=[0] if skip == "omit" else None, n_conv1x1=n_conv1x1, input_channels=CHANNEL_NUMBER if CHANNEL_NUMBER > 1 else 2 * n_frames + 1, name = "dnet_rev")
        elif arch_type == "unetn2n":
            depth = arch_args.pop("n_downsampling", 3)
            dnet = get_dnet_n2n(depth=depth, input_channels=CHANNEL_NUMBER if CHANNEL_NUMBER>1 else 2 * n_frames + 1, **arch_args)
            dnet_rev = None if not MOVIE_TRAINING else get_dnet_n2n(depth=depth, input_channels=CHANNEL_NUMBER if CHANNEL_NUMBER > 1 else 2 * n_frames + 1, name = "dnet_n2n_rev", **arch_args)
        else:
            raise ValueError(f"Unknown architecture: {arch_type}")
        if dnet_rev is not None:
            print(f"using dnet_rev")
        denoiser = BlindDenoiser(n_components, basename=MODEL_NAME, dnet=dnet, nnet_kwargs=nnet_args, dnet_rev=dnet_rev,
                                 convolution=get_convolution(PSF), noise_correlation_kernel = NOISE_CORRELATION_KERNEL, renoise_correlation_range=NOISE_CORRELATION_RANGE,
                                 train_on_central_channel_only=False, dark_noise_sigma=dark_noise_sigma,
                                 noise_ac_analytic=NOISE_AC_ANALYTIC, noise_ac_full_lags=NOISE_AC_FULL_LAGS, noise_kernel_unit_energy=NOISE_KERNEL_UNIT_ENERGY,
                                 noise_ac_dark_correction=NOISE_AC_DARK_CORRECTION, noise_clean_mode=NOISE_CLEAN_MODE, noise_band_cutoff=NOISE_BAND_CUTOFF, noise_clean_ramp=NOISE_CLEAN_RAMP,
                                 size_multiple=get_contraction_factor())
        denoiser.flip_invariance_transpose = False

        if (args.export_only or args.compute_metrics or args.test_predict) and os.path.exists(WEIGHT_PATH):
            assert os.path.exists(WEIGHT_PATH), f"weights {WEIGHT_PATH} not found"
            denoiser.load_weights(WEIGHT_PATH)
            print(f"Weights loaded : {WEIGHT_PATH}", flush=True)
        elif LOAD_WEIGHT_PATH is not None or args.compute_metrics or args.test_predict:
            assert os.path.exists(LOAD_WEIGHT_PATH), f"weights {LOAD_WEIGHT_PATH} not found"
            if os.path.isdir(LOAD_WEIGHT_PATH):
                loaded_model = load_model(LOAD_WEIGHT_PATH)
                denoiser.set_weights(loaded_model.get_weights())
            else:
                denoiser.load_weights(LOAD_WEIGHT_PATH)
            print(f"Weights loaded : {LOAD_WEIGHT_PATH}", flush=True)
        return denoiser

    def export_model(denoiser, path, avg_flip:bool=False):
        if avg_flip:
            if NOISE_CORRELATION_RANGE is None and NOISE_CORRELATION_KERNEL is None: # rotation allowed
                denoiser.set_flip_invariance(True, True, 1)  # if Y and X have different shapes, tensors cannot be concatenated -> n_flip_per_batch=1
            else: # rotation forbidden
                denoiser.set_flip_invariance(True, False, 1)
        else:
            denoiser.set_flip_invariance(False, False, 1)
        #tf.saved_model.save(denoiser.get_inference_model(central_output_channel=True), path)
        inf_model = denoiser.get_inference_model(central_output_channel=False)
        inf_model.save(path, include_optimizer=False, save_traces=True)

    CHANNEL_NUMBER = get_dataset_channel_number(CONFIG)
    if args.export_only:
        print(f"export only: init model with weights: {WEIGHT_PATH} (exist: {os.path.exists(WEIGHT_PATH)})", flush=True)
        denoiser = init_model()
        export_model(denoiser, SAVED_MODEL_PATH)
        print("model saved", flush=True)
    else:
        print(f"init iterator...", flush=True)
        # compute scaling
        CENTER_SCALE = get_dataset_center_scale(CONFIG, dataset_type="TRAIN")
        if CENTER_SCALE is None and args.compute_metrics:
            CENTER_SCALE = get_dataset_center_scale(CONFIG, dataset_type="EVAL")
        if not args.test_predict and not args.test_data_augmentation and not args.compute_metrics:
            print(f"Intensity normalization: center={CENTER_SCALE[0]} scale={CENTER_SCALE[1]}")
            with open(SCALING_FILE, 'w') as f:
                f.write(f'{{"center":{CENTER_SCALE[0]}, "scale":{CENTER_SCALE[1]}}}')
        test_it = None
        if args.test_data_augmentation:
            train_it = get_iterator(CONFIG, init_iterator, step_number=STEP_NUMBER, shuffle=SHUFFLE, center_scale=CENTER_SCALE)
            test_param = CONFIG.get("test_data_augmentation_parameters", {})
            input_only = test_param.get("input_only", True)
            if RENOISE_TRAINING:
                train_it = train_it[0]
                if TRAINING_MODE == 2:
                    input_only = True
            n_iterations = test_param.get("iteration_number", 10)
            root_path = "/dataTemp" if os.path.exists("/dataTemp") else "/data"
            file_path = os.path.join(root_path, "test_data_augmentation.h5")
            idx = test_param.get("batch_index", -1)
            if idx < 0 or idx >= len(train_it):
                idx = random.randint(0, len(train_it)-1)
            inputs = []
            outputs = []
            print(f"Generating {n_iterations} versions of sample {idx}", flush=True)
            for i in range(n_iterations):
                input = train_it[idx]
                if TRAINING_MODE < 2:
                    input, output = input
                    if not input_only:
                        outputs.append(output)
                elif MOVIE_TRAINING:
                    input, output = np.split(input[0], 2, axis=-1)
                    outputs.append(output)
                else:
                    input = input[0]
                inputs.append(input)

                print(f"{i + 1}/{n_iterations}", flush=True)
            train_it.close()
            input = np.stack(inputs, 0)
            transpose_axis = [4, 0, 1, 2, 3]
            input = np.transpose(input, transpose_axis)
            if not input_only:
                output = np.stack(outputs, 0)
                output = np.transpose(output, transpose_axis)
                output_name = "MASKED" if not MOVIE_TRAINING else "previous_frame"
            print(f"writing {1 + (0 if input_only else 1)} x {input.shape} to file: {file_path}", flush=True)
            with h5py.File(file_path, mode='w') as h5pyFile :
                h5pyFile.create_dataset(f"data_aug/batch_idx{idx}/input", data=input)
                if not input_only:
                    h5pyFile.create_dataset(f"data_aug/batch_idx{idx}/output_0_{output_name}", data=output)

        elif args.test_predict:
            scale_f, scale_rev_f = get_scaling_fun(CENTER_SCALE)
            test_param = CONFIG.get("test_data_augmentation_parameters", {})
            root_path = "/dataTemp" if os.path.exists("/dataTemp") else "/data"
            file_path = os.path.join(root_path, "test_data_augmentation.h5")
            idx = test_param.get("batch_index", -1)
            it = get_iterator(CONFIG, init_iterator, step_number=STEP_NUMBER, shuffle=SHUFFLE, dataset_type="EVAL",  center_scale=[0., 1.])
            is_eval_it = it is not None
            if it is None:
                it = get_iterator(CONFIG, init_iterator, step_number=STEP_NUMBER, shuffle=SHUFFLE, center_scale=[0., 1.])
            if idx < 0 or idx >= len(it):
                idx = random.randint(0, len(it)-1)
            if not is_eval_it:
                input, = it[idx]
            else:
                input, true = it[idx]

            denoiser = init_model()
            denoised = denoiser.predict_denoised(scale_f(input), training=False, post_process=True)
            denoised = scale_rev_f(denoised)
            defocus_map = denoiser.predict_defocus_map(scale_f(input))  # None unless the PSF has defocus planes
            with h5py.File(file_path, mode='w') as h5pyFile:
                transpose = lambda im : np.transpose(im, [0, 3, 1, 2] if CHANNEL_NUMBER>1 else [3, 0, 1, 2])
                h5pyFile.create_dataset(f"data_aug/batch_idx{idx}/noisy", data=transpose(input))
                h5pyFile.create_dataset(f"data_aug/batch_idx{idx}/denoised", data=transpose(denoised))
                if defocus_map is not None:  # mean defocus offset (microns) relative to the learned defocus
                    h5pyFile.create_dataset(f"data_aug/batch_idx{idx}/defocus_map", data=transpose(np.asarray(defocus_map)))
                if is_eval_it:
                    h5pyFile.create_dataset(f"data_aug/batch_idx{idx}/groundTruth", data=transpose(true))
            if is_eval_it:
                if CENTER_SCALE[0] == 0. and CENTER_SCALE[1] == 255.:
                    eval_data_range = 255.
                else:
                    eval_data_range = None
                evaluate_model(denoiser, it, CENTER_SCALE, data_range=eval_data_range, verbose=1)


        elif args.compute_metrics:
            raise ValueError("Not supported yet")
        else: # training
            train_it = get_iterator(CONFIG, init_iterator, step_number=STEP_NUMBER, shuffle=SHUFFLE, dataset_type="TRAIN", center_scale=CENTER_SCALE)
            if RENOISE_TRAINING:
                train_it, collapse_test_it = train_it
                if is_list(collapse_test_it): # collapse test performed on first iterator only
                    collapse_test_it = collapse_test_it[0]
            else:
                collapse_test_it = None
            eval_iterator = get_iterator(CONFIG, init_iterator, step_number=STEP_NUMBER, shuffle=SHUFFLE, dataset_type="EVAL", center_scale=CENTER_SCALE)
            # init model
            print("init model...", flush=True)
            denoiser = init_model()
            #print(f"it[0]: {train_it[0][0].shape}, {train_it[0][1].shape}; channels: {denoiser.input_channels}, {denoiser.input_channels}", flush=True)
            if TRAINING_MODE == 2 and NOISE_CORRELATION_RANGE is None and NOISE_CORRELATION_KERNEL is None:
                print("WARNING: masked NNet training without noise correlation")
            if N_EPOCHS > 0: # perform training
                collapse_test_limit=CONFIG["training_parameters"].get("collapse_test_limit", 10) if LOAD_WEIGHT_PATH is None else 0
                inject_raw_mode = ["disabled", "multiframe", "uniform"].index(DENOISING_PARAMETERS.get("inject_raw_mode", "disabled"))
                inject_raw_epochs = DENOISING_PARAMETERS.get("inject_raw_epochs", 0)
                inject_raw_prop = DENOISING_PARAMETERS.get("inject_raw_prop", 0)
                inject_raw_prop_end = DENOISING_PARAMETERS.get("inject_raw_prop_end", 0)
                if inject_raw_mode > 0:
                    assert 0 < inject_raw_prop <= 1, "invalid inject_raw_prop, should be in (0, 1]"
                else:
                    inject_raw_epochs = 0
                print(f"inject raw data: mode={inject_raw_mode} epochs={inject_raw_epochs} prop={inject_raw_prop}")
                #print(f"train it: {train_it[0][0].shape}")
                mask_nnet_epochs = DENOISING_PARAMETERS.get("mask_nnet_epochs",0)
                train_data = train_denoiser(denoiser, train_it,
                                            n_epochs=N_EPOCHS, start_epoch=START_EPOCH, step_number = STEP_NUMBER,
                                            training_mode=TRAINING_MODE, mask_nnet_epochs = mask_nnet_epochs,
                                            inject_raw_mode=inject_raw_mode, inject_raw_data_epochs=inject_raw_epochs, inject_raw_data_prop=inject_raw_prop, inject_raw_data_prop_end=inject_raw_prop_end,
                                            learning_rate=LR, learning_rate_min=MIN_LR, epsilon=EPSILON_RANGE[0], epsilon_min=EPSILON_RANGE[1],
                                            collapse_test_iterator=collapse_test_it, collapse_test_limit=collapse_test_limit,
                                            eval_iterator=eval_iterator, eval_center_scale=CENTER_SCALE, eval_data_range=None, eval_period=1, eval_verbose=0,
                                            weight_path=WEIGHT_PATH, log_path=LOG_PATH, additional_callbacks=None,
                                            fit_kwargs={"workers": WORKERS})
            elif START_EPOCH > 0:
                print("Start Epoch is greater than Epoch number.", flush=True)

            if not args.train_only: # export model
                print("saving model...", flush=True)
                export_model(denoiser, SAVED_MODEL_PATH)
                print("model saved", flush=True)
