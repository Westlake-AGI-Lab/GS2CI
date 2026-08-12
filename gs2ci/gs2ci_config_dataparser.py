"""
GS2CI dataparser configs.
"""

from nerfstudio.plugins.registry_dataparser import DataParserSpecification

from gs2ci.deblur_nerf_dataparser import DeblurNerfDataParserConfig

DeblurNerfDataParser = DataParserSpecification(config=DeblurNerfDataParserConfig())
