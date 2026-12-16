from phyai_orin_int8._build import extension


def load_bf16():
    return extension("bf16")
