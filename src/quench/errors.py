class QuenchError(Exception):
    """Base class for every error Quench raises on purpose."""


class ConfigError(QuenchError):
    pass


class DataError(QuenchError):
    pass


class RewardError(QuenchError):
    pass


class SetupError(QuenchError):
    pass


class PlanError(QuenchError):
    pass
