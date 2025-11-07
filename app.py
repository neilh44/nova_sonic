import streamlit as st
import boto3
import json
from audio_recorder_streamlit import audio_recorder
import re
from dotenv import load_dotenv
load_dotenv()

# Initialize AWS clients
bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')
transcribe = boto3.client('transcribe', region_name='us-east-1')
polly = boto3.client('polly', region_name='us-east-1')

st.title("🎙️ Voice Algebra Tutor")

# Initialize conversation history
if "conversation" not in st.session_state:
    st.session_state.conversation = []

# Display full conversation
for msg in st.session_state.conversation:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("audio"):
            st.audio(msg["audio"], format='audio/mp3')

# Voice input
st.write("🎤 Continue the conversation:")
audio_bytes = audio_recorder(key="voice_input", pause_threshold=2.0)

if audio_bytes:
    with st.spinner("Listening..."):
        # Transcribe audio
        with open("/tmp/input.wav", "wb") as f:
            f.write(audio_bytes)
        
        # Use AWS Transcribe
        transcribe_response = bedrock.invoke_model(
            modelId='amazon.transcribe',
            body=json.dumps({"audio": audio_bytes})
        )
        user_text = json.loads(transcribe_response['body'].read())['transcript']
    
    # Add user message to conversation
    st.session_state.conversation.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)
    
    # Build conversation context for AI
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        
        system_prompt = """You are an algebra tutor in an ongoing conversation. ONLY answer algebra questions.
Refer to previous context when relevant. Use LaTeX for math: $x^2+5x+6$, $$\\frac{a}{b}$$."""
        
        # Build messages with full conversation history
        messages = [{"role": "user", "content": [{"text": system_prompt}]}]
        for msg in st.session_state.conversation[-10:]:  # Last 10 messages for context
            messages.append({
                "role": msg["role"] if msg["role"] == "user" else "assistant",
                "content": [{"text": msg["content"]}]
            })
        
        request = {
            "messages": messages,
            "inferenceConfig": {"maxTokens": 1000, "temperature": 0.7}
        }
        
        # Stream response
        response = bedrock.invoke_model_with_response_stream(
            modelId='us.amazon.nova-micro-v1:0',
            body=json.dumps(request)
        )
        
        for event in response['body']:
            chunk = json.loads(event['chunk']['bytes'])
            if 'contentBlockDelta' in chunk:
                text = chunk['contentBlockDelta']['delta']['text']
                full_response += text
                response_placeholder.markdown(full_response + "▌")
        
        response_placeholder.markdown(full_response)
    
    # Generate voice response
    with st.spinner("Speaking..."):
        # Clean LaTeX for speech
        speech_text = re.sub(r'\$\$.*?\$\$', ' equation ', full_response)
        speech_text = re.sub(r'\$.*?\$', ' ', speech_text)
        speech_text = speech_text.replace("\\", "")
        
        polly_response = polly.synthesize_speech(
            Text=speech_text[:3000],  # Polly limit
            OutputFormat='mp3',
            VoiceId='Joanna',
            Engine='neural'
        )
        
        audio_stream = polly_response['AudioStream'].read()
        st.audio(audio_stream, format='audio/mp3')
    
    # Save to conversation
    st.session_state.conversation.append({
        "role": "assistant", 
        "content": full_response,
        "audio": audio_stream
    })

# Clear conversation button
if st.button("🔄 Clear Conversation"):
    st.session_state.conversation = []
    st.rerun()