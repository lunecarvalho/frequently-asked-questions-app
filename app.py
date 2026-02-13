from transformers import pipeline
import gradio as gr
from contexts import contextos

QA_modelo = pipeline('question-answering', model='deepset/roberta-base-squad2')

def respondendo_faq(pergunta):
    contexto = contextos[pergunta]
    resultado = QA_modelo(question=pergunta, context=contexto)
    return resultado['answer']

app = gr.Interface(
    fn=respondendo_faq,
    inputs=gr.Dropdown(choices=list(contextos.keys()), label="Select your question"),
    outputs='text',
    title='E-commerce FAQ',
    description='Select a question to get an answer from our FAQ.')

if __name__ == "__main__":
    app.launch(share=True)