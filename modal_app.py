"""
Modal deployment for the speech age-verification study.

Runs the full experiment on Modal:

    1. Praat physics features and log-mel spectrograms for speechocean762
    2. the physiological label audit
    3. CNN from scratch, pretrained WavLM features, MFCC and physics models
    4. stacked physics + deep fusion and the sequential concept bottleneck
    5. the 2-bit decision release, Fano bounds and identification attacks
    6. bootstrap benchmarks and multi-session composition
    7. mechanistic interpretability of the CNN
    8. zero-shot transfer to CMU Kids vs LibriSpeech dev-clean

Volumes
-------
    age-ver-work   cached features, fold models and the results folder
    ldc-data       CMU Kids (LDC97S63), already uploaded under cmu_kids_LDC97S63/cmu_kids
"""

import os
import subprocess

import modal


# --------------------------------------------------------------------------- #
#  Configuration                                                               #
# --------------------------------------------------------------------------- #

APP_NAME = "age-ver"

WORK_DIR = "/work"
LDC_DIR = "/ldc"

CMU_KIDS_DIR = f"{LDC_DIR}/cmu_kids_LDC97S63/cmu_kids"
LIBRI_DIR = f"{WORK_DIR}/LibriSpeech/dev-clean"
LIBRI_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"

GPU = "A10G"
TIMEOUT_S = 6 * 60 * 60


# --------------------------------------------------------------------------- #
#  Image and volumes                                                           #
# --------------------------------------------------------------------------- #

image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git", "wget", "libsndfile1")
    .pip_install_from_requirements("requirements.txt")
    .add_local_dir("agever", "/root")
)

# The study code only exists inside the container, so import it there.
with image.imports():
    import pipeline

work_vol = modal.Volume.from_name("age-ver-work", create_if_missing=True)
ldc_vol = modal.Volume.from_name("ldc-data")

app = modal.App(APP_NAME, image=image)


# --------------------------------------------------------------------------- #
#  Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _enter_workdir():
    """Run from the volume so every cache and result file persists."""
    os.makedirs(WORK_DIR, exist_ok=True)
    os.chdir(WORK_DIR)


def _ensure_librispeech():
    """Download LibriSpeech dev-clean into the work volume once."""
    if os.path.isdir(LIBRI_DIR):
        return
    subprocess.run(
        f"wget -q {LIBRI_URL} -O dev-clean.tar.gz && tar xzf dev-clean.tar.gz && rm dev-clean.tar.gz",
        shell=True,
        check=True,
        cwd=WORK_DIR,
    )


# --------------------------------------------------------------------------- #
#  Remote functions                                                            #
# --------------------------------------------------------------------------- #

@app.function(
    gpu=GPU,
    cpu=8,
    memory=32768,
    timeout=TIMEOUT_S,
    volumes={WORK_DIR: work_vol, LDC_DIR: ldc_vol},
)
def run_pipeline(transfer: bool = True, fuse_cnn: bool = True, mech: bool = True):
    """
    Run the whole study end to end and write CSVs to /work/results.

    Parameters
    ----------
    transfer : also run zero-shot transfer to CMU Kids vs LibriSpeech
    fuse_cnn : also train the stacked CNN + physics model (slow)
    mech     : also run the Praat-edit mechanistic interpretability study
    """
    _enter_workdir()

    cmu, libri = None, None
    if transfer:
        _ensure_librispeech()
        cmu, libri = CMU_KIDS_DIR, LIBRI_DIR

    pipeline.main(cmu, libri, out=f"{WORK_DIR}/results", fuse_cnn=fuse_cnn, mech=mech)
    work_vol.commit()


@app.function(
    cpu=8,
    memory=16384,
    timeout=2 * 60 * 60,
    volumes={WORK_DIR: work_vol},
)
def extract_features():
    """Clone speechocean762 and cache Praat features and log-mels (CPU only)."""
    _enter_workdir()

    pipeline.get_data()
    pipeline.features()
    work_vol.commit()


# --------------------------------------------------------------------------- #
#  Local entrypoint                                                            #
# --------------------------------------------------------------------------- #

@app.local_entrypoint()
def main(transfer: bool = True, fuse_cnn: bool = True, mech: bool = True):
    """`modal run modal_app.py` → features on CPU, then the full study on GPU."""
    extract_features.remote()
    run_pipeline.remote(transfer=transfer, fuse_cnn=fuse_cnn, mech=mech)
