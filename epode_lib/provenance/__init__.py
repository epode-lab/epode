"""Where training data comes from and under which terms: licence classification and registry checks."""

from .licenses import LicenseInfo, classify_license
from .registry import Finding, check_registry, read_registry

__all__ = ["Finding", "LicenseInfo", "check_registry", "classify_license", "read_registry"]
