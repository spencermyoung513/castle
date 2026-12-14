from lightning.pytorch.utilities.warnings import PossibleUserWarning


import logging
import warnings


def filter_annoying_outputs() -> None:
    warnings.filterwarnings("ignore", category=PossibleUserWarning)
    warnings.filterwarnings(
        "ignore",
        message=r"`isinstance\(treespec, LeafSpec\)` is deprecated",
        category=FutureWarning,
        module=r"^lightning\.pytorch\.utilities\._pytree$",
    )
    logging.getLogger("lightning.pytorch.utilities.rank_zero").addFilter(
        lambda record: (
            not record.getMessage().startswith(
                "💡 Tip: For seamless cloud logging and experiment tracking"
            )
        )
    )
    # SigLIP 2's default text config warns before the checkpoint config is loaded.
    siglip2_token_warnings = {
        f"Model config: {token} must be `None` or an integer within the vocabulary "
        f"(between 0 and 31999), got {token_id}. This may result in unexpected behavior."
        for token, token_id in (("bos_token_id", 49406), ("eos_token_id", 49407))
    }
    logging.getLogger("transformers.configuration_utils").addFilter(
        lambda record: record.getMessage() not in siglip2_token_warnings
    )
