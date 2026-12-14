"""Build the actual ms-swift training template used by validation and audit."""


def training_template(model_dir, options, *, max_length=None):
    from swift.model import get_processor
    from swift.template import get_template

    processor = get_processor(str(model_dir), model_type=options["model_type"], download_model=False)
    template = get_template(
        processor, template_type=options["template"],
        max_length=options["max_length"] if max_length is None else max_length,
        preserve_thinking=options["preserve_thinking"], loss_scale=options["loss_scale"],
        truncation_strategy="raise",
    )
    template.set_mode("train")
    return template
