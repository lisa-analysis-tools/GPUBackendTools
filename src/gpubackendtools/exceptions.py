"""Definition of GPUBACKENDTOOLS package common exceptions.

:class:`GPUBACKENDTOOLSException` is the root of every ``gpubackendtools`` exception
(catching it also catches the backend-loading exceptions of
:mod:`gpubackendtools.gpubackendtools`). ``ExceptionGroup`` is re-exported (the builtin,
unless the ``exceptiongroup`` package is installed).

A backend constructor or loader says "cannot load here" by raising
:class:`BackendUnavailableException` or a subclass, which the registry catches. The
subclasses that carry installation hints (``MissingDependencies``, ``MissingDriver``, ...)
are in :mod:`gpubackendtools.gpubackendtools`.
"""

try:
    from exceptiongroup import ExceptionGroup
except (ImportError, ModuleNotFoundError):
    ExceptionGroup = ExceptionGroup


class GPUBACKENDTOOLSException(Exception):
    """Base class for GPUBACKENDTOOLS package exceptions."""

    pass


class BackendUnavailableException(GPUBACKENDTOOLSException):
    """Exception raised when the backend is not available.

    :meth:`gpubackendtools.gpubackendtools.BackendsManager._try_loading_backend` catches it
    and marks the backend :class:`~gpubackendtools.gpubackendtools.BackendStatusUnavailable`.
    """


class BackendNotInstalled(BackendUnavailableException):
    """Exception raised when the backend plugin module cannot be imported.

    Raised by :meth:`gpubackendtools.gpubackendtools.Backend._check_module_installed`.
    """


class CudaException(GPUBACKENDTOOLSException):
    """Base class for CUDA-related exceptions."""

    pass


class CuPyException(GPUBACKENDTOOLSException):
    """Base class for CuPy-related exceptions."""

    pass


class MissingDependency(GPUBACKENDTOOLSException):
    """Exception raised when a required dependency is missing.

    A plain exception taking only positional message arguments (unlike
    :class:`gpubackendtools.gpubackendtools.MissingDependencies`, it accepts no
    ``pip_deps`` / ``conda_deps``).
    """

    pass


class ConfigurationException(GPUBACKENDTOOLSException):
    """Base class for errors in the configuration options."""


class ConfigurationMissing(ConfigurationException):
    """Exception raised when a configuration entry has no value."""


class ConfigurationValidationError(ConfigurationException):
    """Exception raised when a configuration entry has an invalid value."""
