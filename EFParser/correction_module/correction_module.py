from EFParser.correction_module.format_correction_helper import FormatCorrectionHelper
from EFParser.correction_module.overgeneral_correction_helper import OverGeneralCorrectionHelper
from EFParser.correction_module.overspecific_correction_helper import OverSpecificCorrectionHelper


class CorrectionModule:
    def __init__(self, model, api_key, base_url, use_format_check=True,
                  use_over_specific_check=True, use_over_general_check = True):
        super().__init__()
        self.format_correction_helper = FormatCorrectionHelper(use_format_check)
        self.overspecific_correction_helper = OverSpecificCorrectionHelper(model, api_key, base_url, use_over_specific_check)
        self.overgeneral_correction_helper = OverGeneralCorrectionHelper(use_over_general_check)

    def check(self, log, log_template, len_examples):

        log_template = self.format_correction_helper.check_format(log, log_template, len_examples)

        log_template = self.overspecific_correction_helper.check_over_specific(log, log_template)

        log_template = self.overgeneral_correction_helper.check_over_general(log, log_template, len_examples)

        return log_template