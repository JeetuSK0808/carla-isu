# Team Carla, ISU-Challenge Track B. Build context: this folder (submission/carla).
FROM isu-challenge-base

# timm provides the ViT architecture. The weights are ours (weights/*.pt), so nothing is
# downloaded at run time. The constraint keeps the base image's CUDA torch build.
COPY requirements.txt /opt/carla/requirements.txt
RUN python -c "import torch; print('torch==' + torch.__version__)" > /opt/carla/constraints.txt \
 && python -m pip install -c /opt/carla/constraints.txt -r /opt/carla/requirements.txt \
 && python -c "import timm; print('timm', timm.__version__)"

# The evaluation mounts this folder read-only at /submission (system.py loads /submission/weights);
# the copy in the image keeps it self-contained (system.py falls back to /opt/carla/weights).
COPY carla_isu/ /opt/carla/carla_isu/
COPY weights/ /opt/carla/weights/
RUN chmod -R a+rX /opt/carla
