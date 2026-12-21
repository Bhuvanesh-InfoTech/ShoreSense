import streamlit as st
from PIL import Image
from detect import load_detector, detect_species
from nlp import load_nlp, extract_report
from rag import load_retriever, answer_question
from triage import full_triage

st.set_page_config(page_title='ShoreSense', page_icon='🐢')

@st.cache_resource          # models and index load once
def load_all():
    return load_detector(), load_nlp(), load_retriever()
detector, nlp_models, retriever = load_all()

DISCLAIMER = 'Educational project only. This is not real rescue advice. Contact local authorities.'
BADGE = {'low': 'green', 'medium': 'orange', 'high': 'red'}

def show_report(rep):
    st.table({k: [rep[k]] for k in ('species', 'condition', 'gear')})
    st.markdown(f":{BADGE[rep['urgency']]}-background[Urgency: {rep['urgency']}]")

def show_guidance(g):
    if g['error']: st.error(g['error'])
    elif 'do not cover this' in g['answer']: st.warning(g['answer'])
    else:
        st.markdown(g['answer'])
        if g['citations']: st.caption('Sources: ' + ', '.join(g['citations']))
        else: st.warning('No source file was cited. Check the chunks below.')
    with st.expander('Retrieved chunks'):
        for d in g['chunks']:
            st.markdown(f"**{d.metadata['source']}**"); st.text(d.page_content)

def open_image(f):
    try: return Image.open(f).convert('RGB')
    except Exception: st.error('That file could not be read as an image.'); st.stop()

def home():
    st.title('ShoreSense')
    st.write('Triage support for stranded or entangled marine animals.')
    for col, t in zip(st.columns(3), ['1. Detect the species', '2. Understand the report', '3. Find cited guidance']):
        col.info(t)

def detection():
    st.title('Species detection')
    f = st.file_uploader('Photo', type=['jpg', 'jpeg', 'png'])
    if f:
        d = detect_species(open_image(f), detector)
        if d: st.image(d['plot'], caption=f"{d['species']} ({d['confidence']:.0%})")
        else: st.warning('No animal detected. Try a clearer photo.')

def understanding():
    st.title('Report understanding')
    text = st.text_area('Describe what you see')
    if st.button('Report'):
        try: show_report(extract_report(text, nlp_models))
        except ValueError as e: st.error(str(e))

def qa():
    st.title('Guidance Q&A')
    q = st.text_input('Question')
    species = st.selectbox('Species (optional)', [''] + list(detector.names.values()))
    region = st.text_input('Region (optional)')
    if st.button('Ask'):
        if not q.strip(): st.error('Please type a question.')
        else: show_guidance(answer_question(q, species, region, retriever))

def triage_page():
    st.title('Full triage')
    f = st.file_uploader('Photo', type=['jpg', 'jpeg', 'png'])
    text = st.text_area('Describe what you see')
    if st.button('Run triage'):
        try:
            r = full_triage(open_image(f) if f else None, text, detector, nlp_models, retriever)
        except ValueError as e:
            st.error(str(e)); return
        if r['warning']: st.warning(r['warning'])
        if r['detection']:
            d = r['detection']; st.image(d['plot'], caption=f"{d['species']} ({d['confidence']:.0%})")
        show_report(r['report'])
        st.subheader('Guidance'); st.caption(r['question'])
        show_guidance(r['guidance'])

page = st.navigation([st.Page(home, title='Home'), st.Page(detection, title='Species detection'),
    st.Page(understanding, title='Report understanding'), st.Page(qa, title='Guidance Q&A'),
    st.Page(triage_page, title='Full triage')])
page.run()
st.divider(); st.caption(DISCLAIMER)
