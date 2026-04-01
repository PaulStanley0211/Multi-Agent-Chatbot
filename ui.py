import gradio as gr

from config import OPENAI_API_KEY
from schemas import AgentState
from pdf_processor import build_vectorstore
from workflow import graph


def chat(user_message: str, history, api_key: str):
    key = api_key or OPENAI_API_KEY
    if not key:
        history = history or []
        history.append((user_message, "No API key found. Please add OPENAI_API_KEY to your .env file or enter it in the field above."))
        return "", history

    if not user_message.strip():
        return "", history

    history = history or []

    initial_state: AgentState = {
        "question": user_message,
        "route": "",
        "context": "",
        "answer": "",
        "agent_used": "",
        "api_key": key,
        "chat_history": history,
    }

    try:
        result = graph.invoke(initial_state)
        answer = result["answer"]
        agent = result["agent_used"]
        reply = f"{answer}\n\n---\n*Answered by: {agent}*"
    except Exception as e:
        reply = f"Error: {e}"

    history.append((user_message, reply))
    return "", history


with gr.Blocks(title="Multi-Agent Chatbot") as demo:
    gr.Markdown("# Multi-Agent Chatbot\nUpload a PDF and ask anything. The right agent answers automatically.")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Settings")
            api_key_input = gr.Textbox(
                label="OpenAI API Key",
                placeholder="Loaded from .env" if OPENAI_API_KEY else "sk-...",
                value=OPENAI_API_KEY,
                type="password",
            )
            gr.Markdown("### Upload PDF")
            pdf_upload = gr.File(
                label="Upload PDF",
                file_types=[".pdf"],
            )
            pdf_status = gr.Textbox(
                label="PDF Status",
                value="No PDF uploaded.",
                interactive=False,
            )
            pdf_upload.change(
                fn=build_vectorstore,
                inputs=[pdf_upload, api_key_input],
                outputs=[pdf_status],
            )

        with gr.Column(scale=3):
            chatbot = gr.Chatbot(label="Chat", height=500)
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask a question...",
                    label="Your message",
                    scale=4,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)
            clear_btn = gr.Button("Clear chat")

    send_btn.click(
        fn=chat,
        inputs=[msg_input, chatbot, api_key_input],
        outputs=[msg_input, chatbot],
    )
    msg_input.submit(
        fn=chat,
        inputs=[msg_input, chatbot, api_key_input],
        outputs=[msg_input, chatbot],
    )
    clear_btn.click(fn=lambda: ([], ""), outputs=[chatbot, msg_input])
