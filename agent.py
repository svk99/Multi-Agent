import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain.agents import initialize_agent, Tool, AgentType
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_experimental.tools import PythonREPLTool
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain.memory import ConversationBufferMemory

# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Streamlit page setup
st.set_page_config(page_title="Chatbot", layout="centered")
st.title("💬 Agentic AI Chatbot")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
user_input = st.chat_input("Type your message...")

if user_input:
    # Display user message
    st.chat_message("user").markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Show a loading spinner while bot processes
    with st.spinner("Thinking..."):
        try:
            llm = GoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=GEMINI_API_KEY)

            # --- 2. Tools: Search + Python ---
            python_tool = PythonREPLTool()

            tools = [
                    TavilySearchResults(
                    max_results=5
                ),
                Tool(
                    name="Python REPL",
                    func=python_tool.run,
                    description="Useful for solving math problems or running Python code"
                ),
            ]

            # --- 3. SQLite Tool ---
            db = SQLDatabase.from_uri("sqlite:///example.db")
            sql_toolkit = SQLDatabaseToolkit(db=db, llm=llm)
            tools.extend(sql_toolkit.get_tools())

            # --- 4. Memory ---
            memory = ConversationBufferMemory(memory_key="chat_history")

            # --- 5. Agent Initialization ---
            agent = initialize_agent(
                tools=tools,
                llm=llm,
                agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
                memory=memory,
                verbose=False
            )

            bot_reply = agent.run(user_input)

        except Exception as e:
            bot_reply = f"⚠️ Error: {str(e)}"

    # Display assistant reply
    st.chat_message("assistant").markdown(bot_reply)
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})