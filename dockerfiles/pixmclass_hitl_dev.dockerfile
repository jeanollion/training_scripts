# Development image for human-in-the-loop training: PixMClass training image with local (hitl branch) versions of dataset_iterator, pix_mclass and training scripts.
# Build with build_hitl_dev.sh
ARG BASE=jeanollion/training_dnn:tf-2.18.0
FROM ${BASE}
ARG KERAS_PKG=""
RUN if [ -n "$KERAS_PKG" ]; then pip install $KERAS_PKG; fi
COPY dataset_iterator /src/dataset_iterator
COPY pix_mclass /src/pix_mclass
RUN sed -i 's/version="[^"]*"/version="0.1.99"/' /src/pix_mclass/setup.py && pip install --no-deps /src/dataset_iterator /src/pix_mclass
COPY training_scripts/training_core.py /training_core.py
COPY training_scripts/training_pixmclass.py /train.py
RUN chmod a+r /training_core.py /train.py
ENV NUMBA_NUM_THREADS=1
ENV TF_USE_LEGACY_KERAS=1
WORKDIR /
ENTRYPOINT ["/bin/bash"]
