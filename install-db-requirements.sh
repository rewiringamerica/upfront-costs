#!/bin/bash
#
# This script is meant to be used as an init script on a Databricks 15.4 LTS
# cluster.

echo "Running install-db-requirements.sh init script."


if [[ $DATABRICKS_RUNTIME_VERSION != "15.4" ]]; then
    # Write error message to both stdout and stderr
    echo "Expected Databricks runtime 15.4, but found ${DATABRICKS_RUNTIME_VERSION}"
    echo "Expected Databricks runtime 15.4, but found ${DATABRICKS_RUNTIME_VERSION}" >&2
    exit 1
fi

echo "Databricks runtime version looks correct: ${DATABRICKS_RUNTIME_VERSION}"


TEMP_REQUIREMENTS=$(mktemp /tmp/requirements.txt.XXXXXX)
cat >"$TEMP_REQUIREMENTS" <<'EOF'
# The contents of this section should be a copy of requirements-db-15.4.txt.
# That way this is a self-contained shell script that can install requirements
# on a Databricks cluster as an init script.
--extra-index-url https://us-central1-python.pkg.dev/cube-machine-learning/rewiring-america-python-repo/simple
appnope==1.0.0 ; (sys_platform == "darwin" or platform_system == "Darwin") and python_version == "3.11"
asgiref==3.13.0 ; python_version == "3.11"
certifi==2026.10.19 ; python_version == "3.11"
colorama==0.4.6 ; (platform_system == "Windows" or sys_platform == "win32") and python_version == "3.11"
cramjam==2.15.0 ; python_version == "3.11"
databricks-sdk==0.67.0 ; python_version == "3.11"
db-dtypes==1.4.2 ; python_version == "3.11"
distro==1.9.0 ; python_version == "3.11"
dmlbootstrap==0.3.2 ; python_version == "3.11"
dmlutils==1.14.0a1 ; python_version == "3.11"
duckdb==1.5.6 ; python_version == "3.11"
eemeter==3.2.0 ; python_version == "3.11"
eeweather==0.3.30 ; python_version == "3.11"
et-xmlfile==2.0.0 ; python_version == "3.11"
gcsfs==2023.5.0 ; python_version == "3.11"
geocoder==1.38.1 ; python_version == "3.11"
google-cloud-bigquery-storage==2.36.2 ; python_version == "3.11"
google-cloud-bigquery==3.30.0 ; python_version == "3.11"
google-cloud-secret-manager==2.26.0 ; python_version == "3.11"
grpc-google-iam-v1==0.14.3 ; python_version == "3.11"
h3==4.5.1 ; python_version == "3.11"
iniconfig==2.3.1 ; python_version == "3.11"
jupyterlab-widgets==1.1.11 ; python_version == "3.11"
keyrings-google-artifactregistry-auth==1.1.2 ; python_version == "3.11"
lazr-restfulclient==0.14.4 ; python_version == "3.11"
lazr-uri==1.0.6 ; python_version == "3.11"
nrel-pysam==7.0.0 ; python_version == "3.11"
nvidia-cublas-cu12==12.1.3.1 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
nvidia-cuda-cupti-cu12==12.1.105 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
nvidia-cuda-nvrtc-cu12==12.1.105 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
nvidia-cuda-runtime-cu12==12.1.105 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
nvidia-cudnn-cu12==9.1.0.70 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
nvidia-cufft-cu12==11.0.2.54 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
nvidia-curand-cu12==10.3.2.106 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
nvidia-cusolver-cu12==11.4.5.107 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
nvidia-cusparse-cu12==12.1.0.106 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
nvidia-nccl-cu12==2.20.5 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
nvidia-nvjitlink-cu12==12.9.86 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
nvidia-nvtx-cu12==12.1.105 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
openpyxl==3.1.5 ; python_version == "3.11"
pip==26.2.2 ; python_version == "3.11"
pluggy==1.7.0 ; python_version == "3.11"
probableparsing==0.0.1 ; python_version == "3.11"
py4j==0.10.9.9 ; python_version == "3.11"
py==1.11.0 ; python_version == "3.11"
pyahocorasick==2.3.1 ; python_version == "3.11"
pyproj==3.7.2 ; python_version == "3.11"
pyspark==3.5.10 ; python_version == "3.11"
pytest==8.3.3 ; python_version == "3.11"
python-crfsuite==0.9.12 ; python_version == "3.11"
python-snappy==0.7.3 ; python_version == "3.11"
pywin32-ctypes==0.2.3 ; python_version == "3.11" and sys_platform == "win32"
pywin32==312 ; sys_platform == "win32" and python_version == "3.11" and platform_python_implementation != "PyPy" or platform_system == "Windows" and python_version == "3.11"
pywinpty==3.1.2 ; python_version == "3.11" and os_name == "nt"
pyzmq==27.3.0 ; python_version == "3.11"
radbcluster==15.4.6 ; python_version == "3.11"
ratelim==0.1.6 ; python_version == "3.11"
retry==0.9.2 ; python_version == "3.11"
scikit-base==1.2.1 ; python_version == "3.11"
selenium==3.0.0 ; python_version == "3.11"
shapely==2.1.2 ; python_version == "3.11"
skpro==2.16.1 ; python_version == "3.11"
timezonefinder==6.5.9 ; python_version == "3.11"
toml==0.10.2 ; python_version == "3.11"
torch==2.4.1 ; python_version == "3.11"
torchvision==0.19.1 ; python_version == "3.11"
triton==3.0.0 ; platform_system == "Linux" and platform_machine == "x86_64" and python_version == "3.11"
usaddress-scourgify==0.6.0 ; python_version == "3.11"
usaddress==0.5.16 ; python_version == "3.11"
usingversion==0.1.2 ; python_version == "3.11"
uvicorn==0.17.6 ; python_version == "3.11"
widgetsnbextension==3.6.10 ; python_version == "3.11"
yaml-config==0.1.5 ; python_version == "3.11"

EOF

echo "TEMP_REQUIREMENTS"
echo "$TEMP_REQUIREMENTS contains:"
echo ------------------
cat "$TEMP_REQUIREMENTS"
echo ------------------

echo
echo

echo "PIP LIST BEFORE INSTALL"
python -m pip list

echo
echo

echo "ADD KEYRING SUPPORT"

# Install keyring support and support for a keyring that
# knows how to auth to google.
python -m pip install keyring keyrings-google-artifactregistry-auth

echo
echo

echo "PIP INSTALL"
python -m pip install \
  --index-url https://us-central1-python.pkg.dev/cube-machine-learning/rewiring-america-python-repo/simple \
  --extra-index-url https://pypi.org/simple/ \
  --keyring-provider import \
  -r "$TEMP_REQUIREMENTS"

echo
echo

echo "PIP LIST AFTER INSTALL"
python -m pip list
