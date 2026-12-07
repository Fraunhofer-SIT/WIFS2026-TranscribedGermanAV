import os

# Lazy imports, so a missing dependency only affects its method. Feature-based
# methods first, then the LLM methods, each in order of publication.
MAIN = ["coav", "fevec", "dv", "stylospeaker", "lambdag", "promptav", "selma", "osst"]
DETERMINISTIC = {"coav", "stylospeaker", "selma"}
LANGUAGES = {"de": "German", "en": "English"}


def build(name, seed=None, lang="de"):
    if name == "coav":
        from methods.coav.coav_method import Coav

        method = Coav(order=5)
    elif name == "fevec":
        from methods.fevec.fevec_de import FeVecDE
        from methods.fevec.fevec_method import FeVec

        method = (FeVecDE if lang == "de" else FeVec)(seed=seed)
    elif name == "dv":
        from methods.dv.dv_de import DVDE
        from methods.dv.dv_method import DV

        method = (DVDE if lang == "de" else DV)(seed=seed)
    elif name == "stylospeaker":
        from methods.stylospeaker.stylospeaker_method import StyloSpeaker

        # The original tags with Stanza, German goes through spaCy.
        method = StyloSpeaker(lang=lang, nlp_backend="stanza" if lang == "en" else "spacy")
    elif name == "lambdag":
        from methods.lambdag.lambdag_method import LambdaG

        method = LambdaG(lowercasing=True, random_seed=seed)
    elif name == "promptav":
        from methods.promptav.promptav_method import PromptAV

        method = PromptAV(seed=42 if seed is None else seed)
    elif name == "selma":
        from methods.selma.selma_method import Selma

        method = Selma(seed=1 if seed is None else seed)
    elif name == "osst":
        from methods.osst.osst_method import Osst

        # The neutralizer samples, a seed makes it reproducible.
        if seed is not None:
            os.environ.setdefault("AVSUITE_OSST_SEED", str(seed))
        method = Osst()
    else:
        raise ValueError(f"unknown method: {name}")
    method.corpus_language = LANGUAGES[lang]
    return method
