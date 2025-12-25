import streamlit as st
from final_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid

#***************************************Utility functions****************************************
def generate_thread_id():
    return uuid.uuid4()

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    # Safely get conversation state
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])  # Avoid KeyError

#********************************************Session setup******************************************
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

add_thread(st.session_state['thread_id'])

#********************************************SIDEBAR UI**********************************************
st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button('🆕 New Chat'):
    reset_chat()    

st.sidebar.header('💬 My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    messages = load_conversation(thread_id)
    
    # Get first user message for preview
    first_user_message = next(
        (msg.content for msg in messages if isinstance(msg, HumanMessage)),
        "New Chat"
    )
    short_title = first_user_message[:40] + ("..." if len(first_user_message) > 40 else "")
    
    # Sidebar entry
    with st.sidebar.container():
        if st.sidebar.button(short_title, key=f"btn_{thread_id}"):
            st.session_state['thread_id'] = thread_id

            temp_msgs = []
            for msg in messages:
                role = 'user' if isinstance(msg, HumanMessage) else 'assistant'
                temp_msgs.append({'role': role, 'content': msg.content})
            st.session_state['message_history'] = temp_msgs

        st.sidebar.caption(f"🆔 {thread_id}")

#********************************************MAIN UI************************************************

# Load and display conversation
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.write(message['content'])  # better formatting

# Chat input
user_input = st.chat_input('Type here...')

if user_input:
    # Add user message
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.write(user_input)
    
    CONFIG = {
        'configurable': {'thread_id': st.session_state['thread_id']},
        "metadata": {"thread_id": st.session_state['thread_id']},
        "run_name": "chat_turn"
    }

    # ============================ STREAMING WITH TOOL STATUS ============================
    with st.chat_message("assistant"):
        status_holder = {"box": None}   # to show tool running status

        def ai_only_stream():

            for step in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                # Robust message unpack
                if isinstance(step, tuple):
                    message_chunk, metadata = step
                else:
                    message_chunk, metadata = step, None

                # Detect tool execution (ToolMessage OR AIMessage with tool call)
                if isinstance(message_chunk, ToolMessage) or (
                    isinstance(message_chunk, AIMessage)
                    and getattr(message_chunk, "tool_calls", None)
                ):
                    tool_name = getattr(message_chunk, "name", "tool")

                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                # Yield assistant text tokens only
                if isinstance(message_chunk, AIMessage) and not getattr(
                    message_chunk, "tool_calls", None
                ):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream()) or ""  # avoid None

        # Close the tool status box
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    # Save assistant response
    st.session_state['message_history'].append(
        {'role': 'assistant', 'content': ai_message}
    )
