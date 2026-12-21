from detect import detect_species
from nlp import extract_report
from rag import answer_question

# 'detector or report name (lowercase, spaces)' -> shared name. Edit after comparing the two lists.
SPECIES_MAP = {}

def norm(s):
    s = s.lower().replace('_', ' ').replace('-', ' ').strip()
    return SPECIES_MAP.get(s, s)

def full_triage(image, text, detector, nlp_models, retriever):
    report = extract_report(text, nlp_models)
    det = detect_species(image, detector) if image is not None else None
    img_sp = norm(det['species']) if det else None
    txt_sp = norm(report['species'])
    warning, species = None, img_sp or txt_sp
    if det is None:
        warning = 'No animal detected in the photo. Using the species from the text.'
    elif txt_sp != 'unknown' and txt_sp != img_sp:
        warning = f'Mismatch: photo suggests {img_sp}, text says {txt_sp}. Please check. Guidance covers both.'
        species = f'{img_sp} or {txt_sp}'
    question = f"What should I do about an animal (condition: {report['condition']})"
    if report['gear'] != 'none': question += f" involving {report['gear'].replace('_', ' ')}"
    question += ', what distance should I keep, and whom should I report it to?'
    return {'detection': det, 'report': report, 'warning': warning,
            'question': question, 'guidance': answer_question(question, species, retriever=retriever)}
