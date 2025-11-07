import streamlit as st
import boto3
import json
from audio_recorder_streamlit import audio_recorder
import re
import logging
import time
import tempfile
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

# S3 bucket name (create one: aws s3 mb s3://algebra-audio-bucket)
S3_BUCKET = os.environ.get('S3_BUCKET', 'algebra-audio-bucket')

st.title("🎙️ Voice Algebra Tutor")

# Initialize conversation
if "conversation" not in st.session_state:
    st.session_state.conversation = []
    # Add welcome message with auto-play audio
    welcome_msg = "Hello! I'm your AI Algebra Assistant. I can help you with algebra questions like solving equations, factoring polynomials, working with functions, and more. Please ask me any algebra-related question!"
    st.session_state.conversation.append({"role": "assistant", "content": welcome_msg, "audio": None})
    
    # Generate and auto-play welcome audio
    try:
        polly = boto3.client('polly', region_name='us-east-1')
        polly_response = polly.synthesize_speech(
            Text=welcome_msg,
            OutputFormat='mp3',
            VoiceId='Joanna',
            Engine='neural'
        )
        welcome_audio = polly_response['AudioStream'].read()
        st.session_state.conversation[0]["audio"] = welcome_audio
        
        # Auto-play welcome message
        audio_base64 = base64.b64encode(welcome_audio).decode()
        st.markdown(f'<audio autoplay><source src="data:audio/mp3;base64,{audio_base64}"></audio>', 
                   unsafe_allow_html=True)
    except:
        pass

# Display conversation history
for msg in st.session_state.conversation:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Don't display audio player - it will auto-play

# Voice input
st.write("🎤 Ask your algebra question:")
audio_bytes = audio_recorder(pause_threshold=2.0, key="recorder")

if audio_bytes:
    logger.info(f"Received audio: {len(audio_bytes)} bytes")
    
    with st.spinner("🎧 Transcribing with AWS..."):
        try:
            # Create unique job name
            job_name = f"algebra-{int(time.time())}"
            s3_key = f"{job_name}.wav"
            
            # Upload to S3
            logger.info(f"Uploading to S3: {S3_BUCKET}/{s3_key}")
            s3.put_object(Bucket=S3_BUCKET, Key=s3_key, Body=audio_bytes)
            
            # Start transcription
            logger.info("Starting AWS Transcribe job...")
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
                    # Get transcript
                    transcript_uri = status['TranscriptionJob']['Transcript']['TranscriptFileUri']
                    logger.info(f"Fetching transcript from: {transcript_uri}")
                    
                    with urllib.request.urlopen(transcript_uri) as response:
                        transcript_data = json.loads(response.read())
                        user_text = transcript_data['results']['transcripts'][0]['transcript']
                    
                    if not user_text or user_text.strip() == "":
                        st.warning("⚠️ Could not understand audio. Please speak clearly and try again.")
                        st.stop()
                    
                    logger.info(f"Transcription: {user_text}")
                    break
                elif job_status == 'FAILED':
                    raise Exception("Transcription job failed")
                
                time.sleep(1)
            
            # Cleanup
            s3.delete_object(Bucket=S3_BUCKET, Key=s3_key)
            transcribe.delete_transcription_job(TranscriptionJobName=job_name)
            
        except Exception as e:
            logger.error(f"AWS Transcribe error: {e}", exc_info=True)
            st.error(f"❌ Transcription error: {e}")
            st.info("💡 Make sure you have S3 bucket created and proper permissions")
            st.stop()
    
    # Add user message
    st.session_state.conversation.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(f"**You said:** {user_text}")
    
    # Get AI response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        
        try:
            logger.info("Building AI request...")
            
            system_prompt = """You are an AI Algebra Assistant in an ongoing conversation. 

IMPORTANT RULES:
1. You ONLY answer algebra-related questions (equations, polynomials, functions, factoring, quadratic formula, systems of equations, inequalities, etc.)
2. If asked about non-algebra topics, politely say: "I'm an AI Algebra Assistant and I can only help with algebra questions. Please ask me about equations, polynomials, functions, or other algebra topics."
3. For algebra questions: Provide clear, step-by-step explanations using LaTeX notation for math expressions.
4. Use LaTeX format: $x^2+5x+6$ for inline math, $\\frac{-b \\pm \\sqrt{b^2-4ac}}{2a}$ for display math.
5. Be friendly, encouraging, and educational in your responses."""
            
            messages = []
            for msg in st.session_state.conversation[-8:]:  # Keep more context
                messages.append({
                    "role": "user" if msg["role"] == "user" else "assistant",
                    "content": [{"text": msg["content"]}]
                })
            
            request = {
                "messages": messages,
                "system": [{"text": system_prompt}],
                "inferenceConfig": {"maxTokens": 1000, "temperature": 0.7}
            }
            
            logger.info("Invoking Nova model...")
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
            logger.info(f"AI response: {len(full_response)} chars")
            
        except Exception as e:
            logger.error(f"AI error: {e}", exc_info=True)
            st.error(f"❌ AI Error: {e}")
            st.stop()
    
    # Generate voice
    with st.spinner("🔊 Generating speech..."):
        try:
            logger.info("Generating speech with Polly...")
            
            speech_text = full_response
            speech_text = re.sub(r'\$\$.+?\$\
    
    st.session_state.conversation.append({
        "role": "assistant",
        "content": full_response,
        "audio": audio_stream
    })

if st.button("🔄 Clear Conversation"):
    st.session_state.conversation = []
    st.rerun()
, ' equation ', speech_text, flags=re.DOTALL)
            speech_text = re.sub(r'\$.+?\
    
    st.session_state.conversation.append({
        "role": "assistant",
        "content": full_response,
        "audio": audio_stream
    })

if st.button("🔄 Clear Conversation"):
    st.session_state.conversation = []
    st.rerun()
, ' ', speech_text)
            speech_text = speech_text.replace('\\', '').replace('{', '').replace('}', '')
            
            polly_response = polly.synthesize_speech(
                Text=speech_text[:3000],
                OutputFormat='mp3',
                VoiceId='Joanna',
                Engine='neural'
            )
            
            audio_stream = polly_response['AudioStream'].read()
            
            # Auto-play audio using HTML5 audio with autoplay
            import base64
            audio_base64 = base64.b64encode(audio_stream).decode()
            audio_html = f"""
                <audio autoplay>
                    <source src="data:audio/mp3;base64,{audio_base64}" type="audio/mp3">
                </audio>
            """
            st.markdown(audio_html, unsafe_allow_html=True)
            
            logger.info("Speech generated and auto-playing")
            
        except Exception as e:
            logger.error(f"Polly error: {e}", exc_info=True)
            st.warning(f"⚠️ Could not generate voice: {e}")
            audio_stream = None
    
    st.session_state.conversation.append({
        "role": "assistant",
        "content": full_response,
        "audio": audio_stream
    })

if st.button("🔄 Clear Conversation"):
    st.session_state.conversation = []
    st.rerun()