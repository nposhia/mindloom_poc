import os
import time
import json
from flask import Flask, request, jsonify, render_template
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

app = Flask(__name__)

assistant_id = None
try:
    assistant = client.beta.assistants.create(
        name="Mindloom 2.0 Content Agent",
        instructions=(
            "You are an expert content creation and enhancement agent for Mindloom. "
            "Your primary goal is to help users draft, enhance, and iterate on content. "
            "1. When a user wants to create content, use the `generate_draft` tool. "
            "2. When a user wants to improve existing text, use the `enhance_text` tool. The text to be enhanced is provided by the system, not from the chat history. You only need to extract the user's *instruction* for the enhancement from their message (e.g., 'make it longer', 'fix grammar'). Do not ask for the text, as it is already provided to the tool."
            "3. When a user asks for feedback on their draft, use the `get_feedback` tool. You will need to extract the persona for the feedback from the user's request (e.g., 'give me feedback from a marketer')."
            "4. When a user wants to apply feedback to their draft, use the `apply_feedback` tool."
            "Always be helpful and clear in your responses."
        ),
        model="gpt-4o",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "generate_draft",
                    "description": "Generates a new draft of content based on a user-provided topic.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "topic": {
                                "type": "string",
                                "description": "The subject or topic for the new content draft.",
                            },
                        },
                        "required": ["topic"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "enhance_text",
                    "description": "Enhances or modifies existing text based on a user's specific request (e.g., 'make it more persuasive', 'fix grammar').",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "enhancement_request": {
                                "type": "string",
                                "description": "The user's specific instruction for how to enhance the text (e.g., 'make it sound more professional', 'make it lengthy').",
                            },
                        },
                        "required": ["enhancement_request"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_feedback",
                    "description": "Generates feedback on a draft from a specific persona's point of view.",
                     "parameters": {
                        "type": "object",
                        "properties": {
                            "persona": {
                                "type": "string",
                                "description": "The persona to use for the feedback (e.g., 'Chief Cricket Analyst', 'Marketing Manager').",
                            },
                        },
                        "required": ["persona"],
                    },
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "apply_feedback",
                    "description": "Applies feedback to a draft to improve it.",
                     "parameters": {
                        "type": "object",
                        "properties": {
                            "feedback": {
                                "type": "string",
                                "description": "The feedback to apply to the draft.",
                            },
                        },
                        "required": ["feedback"],
                    },
                }
            }
        ],
    )
    assistant_id = assistant.id
    print(f"New Assistant created with ID: {assistant_id}")
except Exception as e:
    print(f"Error creating assistant: {e}")
    exit()

def generate_draft(topic):
    """Uses GPT to generate a full draft based on a topic."""
    print(f"[Tool Call] Generating draft for topic: {topic}")
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a skilled content writer."},
                {"role": "user", "content": f"Please write a well-structured draft for a blog post about '{topic}'. Include a title, an introduction, several body paragraphs, and a conclusion."}
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"An error occurred while generating the draft: {e}"

def enhance_text(original_text, enhancement_request):
    """Uses GPT to enhance text based on a request."""
    print(f"[Tool Call] Enhancing text with request: {enhancement_request}")
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a skilled content editor."},
                {"role": "user", "content": f"Please enhance the following text based on this request: '{enhancement_request}'.\n\nOriginal Text:\n---\n{original_text}"}
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"An error occurred while enhancing the text: {e}"

def get_feedback(draft, persona):
    """Generates feedback on a draft from a specific persona."""
    print(f"[Tool Call] Getting feedback for persona: {persona}")
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": f"You are a helpful assistant providing feedback from the perspective of a {persona}."},
                {"role": "user", "content": f"Please provide constructive feedback on the following draft:\n\n---\n{draft}"}
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"An error occurred while getting feedback: {e}"

def apply_feedback(draft, feedback):
    """Applies feedback to a draft to improve it."""
    print(f"[Tool Call] Applying feedback: {feedback}")
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a skilled content editor."},
                {"role": "user", "content": f"Please rewrite the following draft to incorporate this feedback:\n\nFeedback:\n{feedback}\n\nDraft:\n---\n{draft}"}
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"An error occurred while applying feedback: {e}"

@app.route('/')
def index():
    """Serve the main HTML file."""
    return render_template('index.html')

@app.route('/start', methods=['GET'])
def start_conversation():
    """Create a new thread for a new user session."""
    try:
        thread = client.beta.threads.create()
        print(f"New thread created with ID: {thread.id}")
        return jsonify({"thread_id": thread.id})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/chat', methods=['POST'])
def chat():
    """Handle a user message, run the assistant, and return the response."""
    data = request.json
    thread_id = data.get('thread_id')
    user_message = data.get('message')
    current_draft = data.get('draft', '')

    if not thread_id:
        return jsonify({"error": "Missing thread_id"}), 400

    client.beta.threads.messages.create(thread_id=thread_id, role="user", content=user_message)
    run = client.beta.threads.runs.create(thread_id=thread_id, assistant_id=assistant_id)

    last_tool_output = None
    last_tool_type = None

    while run.status in ['queued', 'in_progress', 'requires_action']:
        if run.status == 'requires_action':
            tool_outputs = []
            for tool_call in run.required_action.submit_tool_outputs.tool_calls:
                function_name = tool_call.function.name
                arguments = json.loads(tool_call.function.arguments)
                
                output = None
                if function_name == "generate_draft":
                    output = generate_draft(topic=arguments['topic'])
                    last_tool_type = "draft"
                elif function_name == "enhance_text":
                    if not current_draft:
                        output = "Error: There is no draft to enhance. Please provide a draft in the 'Original Draft' box first."
                    else:
                        output = enhance_text(original_text=current_draft, enhancement_request=arguments['enhancement_request'])
                    last_tool_type = "enhancement"
                elif function_name == "get_feedback":
                    if not current_draft:
                        output = "Error: There is no draft to get feedback on. Please provide a draft first."
                    else:
                        output = get_feedback(draft=current_draft, persona=arguments['persona'])
                    last_tool_type = "feedback"
                elif function_name == "apply_feedback":
                    if not current_draft:
                        output = "Error: There is no draft to apply feedback to. Please provide a draft first."
                    else:
                        output = apply_feedback(draft=current_draft, feedback=arguments['feedback'])
                    last_tool_type = "enhancement"
                
                if output:
                    last_tool_output = output
                    tool_outputs.append({"tool_call_id": tool_call.id, "output": output})

            client.beta.threads.runs.submit_tool_outputs(thread_id=thread_id, run_id=run.id, tool_outputs=tool_outputs)
        
        time.sleep(1)
        run = client.beta.threads.runs.retrieve(thread_id=thread_id, run_id=run.id)

    if run.status == 'completed':
        messages = client.beta.threads.messages.list(thread_id=thread_id)
        assistant_message = messages.data[0].content[0].text.value
        
        response_data = {
            "assistant_message": assistant_message,
            "tool_output": last_tool_output,
            "tool_type": last_tool_type
        }
        return jsonify(response_data)
    else:
        return jsonify({"error": f"Run failed with status: {run.status}"}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5001)
