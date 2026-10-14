"""Workload registry. Resolves config["workload"] into a Workload instance."""

from .pbi_taxpayer import PbiTaxpayerWorkload
from .ssb_flat import SsbFlatWorkload


def make_workload(config):
    kind = config["workload"]
    if kind == "ssbflat":
        return SsbFlatWorkload(sf=config.get("sf", 1))
    if kind == "pbi_taxpayer":
        # Instance is pinned to Taxpayer_2, see the workload docstring.
        return PbiTaxpayerWorkload()
    raise ValueError(f"unknown workload: {kind}")
