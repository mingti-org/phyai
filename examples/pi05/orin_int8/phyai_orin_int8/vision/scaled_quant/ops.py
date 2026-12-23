from phyai_orin_int8._build import extension


def load():
    return extension("scaled_quant")
