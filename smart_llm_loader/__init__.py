import logging
import platform
import shutil

logger = logging.getLogger(__name__)


def check_poppler_installation() -> bool:
    """Check whether poppler (pdftoppm) is available on PATH.

    Returns True if found, False otherwise. Emits a warning with install
    instructions when missing. Safe to call multiple times.
    """
    if shutil.which("pdftoppm"):
        return True

    system = platform.system().lower()
    instructions = {
        "darwin": "Install poppler using: brew install poppler",
        "linux": (
            "Install poppler using: sudo apt-get install poppler-utils "
            "(Ubuntu/Debian) or sudo yum install poppler-utils (CentOS/RHEL)"
        ),
        "windows": (
            "Download poppler from https://github.com/oschwartz10612/poppler-windows/releases/ "
            "and add its bin directory to your PATH"
        ),
    }
    logger.warning(
        "Required system dependency 'poppler' (pdftoppm) not found on PATH. "
        "PDF processing will fail until it is installed. %s",
        instructions.get(system, "Please install poppler for your operating system."),
    )
    return False


from .document_loader import SmartLLMLoader  # noqa: E402

__all__ = ["SmartLLMLoader", "check_poppler_installation"]
__version__ = "0.1.1"
