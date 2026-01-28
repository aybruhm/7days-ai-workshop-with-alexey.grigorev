import os
import sys
import asyncio

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import streamlit as st
from tqdm.auto import tqdm
from pydantic_ai import Agent

from src.agents import faq_agent_v2
from src.utils.archives import read_json_file
from src.logger import log_interaction_to_file
from src.retrieval import _load_embeddings_and_data, embedding_model


@st.cache_resource
def load_resources():
    """Load and cache the FAQ data and embeddings for search."""
    dtc_faq = asyncio.run(read_json_file("src/static/archives/DataTalksClub_faq.json"))
    if not dtc_faq:
        st.error("No documents found in DataTalksClub_faq.json")
        return None

    de_dtc_faq = [d for d in dtc_faq if "data-engineering" in d["filename"]]  # type: ignore

    faq_embeddings = []
    for d in tqdm(de_dtc_faq, desc="Computing embeddings"):
        text = d["question"] + " " + d["content"]  # type: ignore
        v = embedding_model.encode(text)
        faq_embeddings.append(v)

    faq_embeddings = np.array(faq_embeddings)
    _load_embeddings_and_data(faq_embeddings, de_dtc_faq)  # type: ignore

    return True


def create_agent():
    """Create a fresh agent instance."""
    return faq_agent_v2()


def main():
    st.set_page_config(page_title="AI FAQ Assistant", page_icon="🤖", layout="wide")

    st.title("🤖 AI FAQ Assistant")
    st.caption("Ask me anything about the DataTalksClub/faq repository")

    # Load resources
    if not load_resources():
        st.error("Failed to load resources. Please check the data files.")
        return

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Create agent
    agent = create_agent()

    # Chat input
    if prompt := st.chat_input("Ask me anything about the Data Engineering course..."):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Assistant message (streamed)
        with st.chat_message("assistant"):
            response_text = st.write_stream(stream_response(agent, prompt))

        # Save full response to history
        final_text = getattr(st.session_state, "_last_response", response_text)
        st.session_state.messages.append({"role": "assistant", "content": final_text})


# --- Streaming helper ---
def stream_response(agent: Agent, prompt: str):
    """Stream response from agent in real-time, properly handling async context managers."""
    import queue
    import threading
    from streamlit.runtime.scriptrunner import add_script_run_ctx

    chunk_queue = queue.Queue()
    exception_holder = []

    async def async_producer():
        """Run the async stream and put chunks into a queue."""
        try:
            async with agent.run_stream(user_prompt=prompt) as result:
                last_len = 0
                full_text = ""
                async for chunk in result.stream_output(debounce_by=0.01):
                    # stream only the delta
                    new_text = chunk[last_len:]
                    last_len = len(chunk)
                    full_text = chunk
                    if new_text:
                        chunk_queue.put(new_text)

                # log once complete
                await log_interaction_to_file(agent, result.new_messages())
                st.session_state._last_response = full_text
        except Exception as e:
            exception_holder.append(e)
        finally:
            chunk_queue.put(None)  # Signal completion

    def run_async_in_thread():
        """
        Run the async producer in a new event loop in a separate thread.
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(async_producer())
        finally:
            loop.close()

    # Start the async operation in a background thread
    thread = threading.Thread(target=run_async_in_thread, daemon=True)

    # Add Streamlit context to the thread to suppress warnings
    add_script_run_ctx(thread)
    thread.start()

    # Yield chunks as they arrive
    while True:
        chunk = chunk_queue.get()
        if chunk is None:  # Completion signal
            break
        if exception_holder:
            raise exception_holder[0]
        yield chunk

    thread.join()
    if exception_holder:
        raise exception_holder[0]


if __name__ == "__main__":
    main()
