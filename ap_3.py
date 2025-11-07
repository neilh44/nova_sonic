import streamlit as st
import boto3
import json
from audio_recorder_streamlit import audio_recorder
import re
import logging
import time
import os
import ssl
import urllib.request
import base64

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Fix SSL certificate issue for macOS
ssl._create_default_https_context = ssl._create_unverified_context

# Initialize AWS clients
bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')
transcribe = boto3.client('transcribe', region_name='us-east-1')
s3 = boto3.client('s3', region_name='us-east-1')
polly = boto3.client('polly', region_name='us-east-1')

# S3 bucket name
S3_BUCKET = os.environ.get('S3_BUCKET', 'algebra-audio-bucket')

st.title("🎙️ Voice Algebra Tutor (Continuous Mode)")
st.write("💡 **Speak your question, then pause. The system will automatically respond!**")

# Initialize conversation and state
if "conversation" not in st.session_state:
    st.session_state.conversation = []
    st.session_state.processing = False
    st.session_state.last_audio_hash = None
    
    # Add welcome message with auto-play audio
    welcome_msg = "Hello! I'm your AI Algebra Assistant. I can help you with algebra questions like solving equations, factoring polynomials, working with functions, and more. Please ask me any algebra-related question!"
    st.session_state.conversation.append({"role": "assistant", "content": welcome_msg})
    
    # Generate and auto-play welcome audio
    try:
        polly_response = polly.synthesize_speech(
            Text=welcome_msg,
            OutputFormat='mp3',
            VoiceId='Joanna',
            Engine='neural'
        )
        welcome_audio = polly_response['AudioStream'].read()
        audio_base64 = base64.b64encode(welcome_audio).decode()
        st.markdown(f'<audio autoplay><source src="data:audio/mp3;base64,{audio_base64}"></audio>', 
                   unsafe_allow_html=True)
    except Exception as e:
        logger.error(f"Welcome audio error: {e}")

# Display conversation history
for msg in st.session_state.conversation:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Continuous voice input with automatic silence detection
st.write("🎤 **Listening... (speak and pause for 2 seconds)**")
audio_bytes = audio_recorder(
    pause_threshold=2.0,
    sample_rate=16000,
    key="continuous_recorder"
)

# Process audio when new recording is detected
if audio_bytes and not st.session_state.processing:
    # Check if this is new audio (prevent reprocessing)
    audio_hash = hash(audio_bytes)
    if audio_hash != st.session_state.last_audio_hash:
        st.session_state.last_audio_hash = audio_hash
        st.session_state.processing = True
        
        logger.info(f"New audio detected: {len(audio_bytes)} bytes")
        
        # Transcription
        with st.spinner("🎧 Listening..."):
            try:
                job_name = f"algebra-{int(time.time())}"
                s3_key = f"{job_name}.wav"
                
                # Upload to S3
                s3.put_object(Bucket=S3_BUCKET, Key=s3_key, Body=audio_bytes)
                
                # Start transcription
                transcribe.start_transcription_job(
                    TranscriptionJobName=job_name,
                    Media={'MediaFileUri': f's3://{S3_BUCKET}/{s3_key}'},
                    MediaFormat='wav',
                    LanguageCode='en-US'
                )
                
                # Wait for completion
                while True:
                    status = transcribe.get_transcription_job(TranscriptionJobName=job_name)
                    job_status = status['TranscriptionJob']['TranscriptionJobStatus']
                    
                    if job_status == 'COMPLETED':
                        transcript_uri = status['TranscriptionJob']['Transcript']['TranscriptFileUri']
                        with urllib.request.urlopen(transcript_uri) as response:
                            transcript_data = json.loads(response.read())
                            user_text = transcript_data['results']['transcripts'][0]['transcript']
                        
                        if not user_text or user_text.strip() == "":
                            st.warning("⚠️ Could not understand. Please speak clearly.")
                            st.session_state.processing = False
                            st.rerun()
                        
                        logger.info(f"Transcription: {user_text}")
                        break
                    elif job_status == 'FAILED':
                        raise Exception("Transcription failed")
                    
                    time.sleep(0.5)
                
                # Cleanup
                s3.delete_object(Bucket=S3_BUCKET, Key=s3_key)
                transcribe.delete_transcription_job(TranscriptionJobName=job_name)
                
            except Exception as e:
                logger.error(f"Transcribe error: {e}")
                st.error(f"❌ Error: {e}")
                st.session_state.processing = False
                st.rerun()
        
        # Add user message
        st.session_state.conversation.append({"role": "user", "content": user_text})
        with st.chat_message("user"):
            st.markdown(f"**You:** {user_text}")
        
        # Get AI response
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            
            try:
                system_prompt = """You are an AI Algebra Assistant in an ongoing conversation. 

IMPORTANT RULES:
1. You ONLY answer algebra-related questions (equations, polynomials, functions, factoring, quadratic formula, systems of equations, inequalities, etc.)
2. If asked about non-algebra topics, politely say: "I'm an AI Algebra Assistant and I can only help with algebra questions. Please ask me about equations, polynomials, functions, or other algebra topics."
3. For algebra questions: Provide clear, step-by-step explanations using LaTeX notation for math expressions.
4. Use LaTeX format: $x^2+5x+6$ for inline math, $\\frac{-b \\pm \\sqrt{b^2-4ac}}{2a}$ for display math.
5. Be friendly, encouraging, and educational. Keep responses conversational and concise."""
                
                messages = []
                # Filter out initial welcome message and ensure first message is from user
                conversation_history = [msg for msg in st.session_state.conversation if msg["role"] == "user" or msg["role"] == "assistant"]
                
                # Get last 10 messages, but skip if first is assistant
                recent_messages = conversation_history[-10:]
                for i, msg in enumerate(recent_messages):
                    # Skip assistant message if it's the first message
                    if i == 0 and msg["role"] == "assistant":
                        continue
                    messages.append({
                        "role": "user" if msg["role"] == "user" else "assistant",
                        "content": [{"text": msg["content"]}]
                    })
                
                request = {
                    "messages": messages,
                    "system": [{"text": system_prompt}],
                    "inferenceConfig": {"maxTokens": 1000, "temperature": 0.7}
                }
                
                response = bedrock_runtime.invoke_model_with_response_stream(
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
                
            except Exception as e:
                logger.error(f"AI error: {e}")
                st.error(f"❌ AI Error: {e}")
                st.session_state.processing = False
                st.rerun()
        
        # Generate and auto-play voice response
        audio_stream = None
        with st.spinner("🔊 Speaking..."):
            try:
                # Clean text for speech - remove LaTeX formatting
                speech_text = full_response
                speech_text = re.sub(r'\$\$[^\$]+\$\$', ' equation ', speech_text)
                speech_text = re.sub(r'\$[^\$]+\$', ' ', speech_text)
                speech_text = speech_text.replace('\\', '').replace('{', '').replace('}', '')
                
                polly_response = polly.synthesize_speech(
                    Text=speech_text[:3000],
                    OutputFormat='mp3',
                    VoiceId='Joanna',
                    Engine='neural'
                )
                
                audio_stream = polly_response['AudioStream'].read()
                
                # Calculate approximate audio duration (rough estimate: 150 words per minute)
                word_count = len(speech_text.split())
                audio_duration = (word_count / 150) * 60  # seconds
                
                # Auto-play audio
                audio_base64 = base64.b64encode(audio_stream).decode()
                st.markdown(f'<audio autoplay><source src="data:audio/mp3;base64,{audio_base64}"></audio>', 
                           unsafe_allow_html=True)
                
                logger.info(f"Response spoken (estimated {audio_duration:.1f}s)")
                
            except Exception as e:
                logger.error(f"Polly error: {e}")
                st.warning(f"⚠️ Could not generate voice: {e}")
                audio_duration = 0
        
        # Add assistant message to conversation
        st.session_state.conversation.append({
            "role": "assistant",
            "content": full_response
        })
        
        # Reset processing flag
        st.session_state.processing = False
        
        # Wait for audio to finish playing before rerunning
        if audio_stream:
            time.sleep(max(audio_duration + 1, 3))  # Wait for audio + 1 second buffer, minimum 3 seconds
        
        st.rerun()

# Clear conversation button
col1, col2 = st.columns([1, 4])
with col1:
    if st.button("🔄 Clear"):
        st.session_state.conversation = []
        st.session_state.processing = False
        st.session_state.last_audio_hash = None
        st.rerun()