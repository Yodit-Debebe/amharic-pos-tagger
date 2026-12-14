"""Web interface:  pip install gradio ; python app.py"""
import gradio as gr
from tagger import tag

def run(text):
    return [[w, t, 'yes' if unk else ''] for w, t, unk in tag(text)] or [['', '', '']]

gr.Interface(fn=run, inputs=gr.Textbox(label='Amharic sentence', lines=3),
             outputs=gr.Dataframe(headers=['word', 'tag', 'unknown']),
             title='Amharic POS Tagger (HMM + Viterbi)').launch()
