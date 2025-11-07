import streamlit as st
import boto3
import json
from audio_recorder_streamlit import audio_recorder
import re
import logging
import time
import tempfile
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize AWS clients
bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')
transcribe = boto3.client('transcribe', region_name='us-east-1')
s3 = boto3.client('s3', region_name='us-east-1')
polly = boto3.client('polly', region_name='us-east-1')

# S3 bucket name (create one: aws s3 mb s3://algebra-audio-bucket)
S3_BUCKET = os.environ.get('S3_BUCKET', 'algebra-audio-bucket')

st.title("🎙️ Voice Algebra Tutor (AWS)")

# Initialize conversation
if "conversation" not in st.session_state:
    st.session_state.conversation = []

# Display conversation history
for msg in st.session_state.conversation:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("audio"):
            st.audio(msg["audio"], format='audio/mp3')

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
                    import urllib.request
                    with urllib.request.urlopen(transcript_uri) as response:
                        transcript_data = json.loads(response.read())
                        user_text = transcript_data['results']['transcripts'][0]['transcript']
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
            
            system_prompt = """You are an algebra tutor. ONLY answer algebra questions.
If not algebra, say: "I only help with algebra topics."
For algebra: explain step-by-step using LaTeX ($x^2+5x+6$, $$\\frac{-b}{2a}$$)."""
            
            messages = []
            for msg in st.session_state.conversation[-6:]:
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
            speech_text = re.sub(r'\$\$.+?\$\$', ' equation ', speech_text, flags=re.DOTALL)
            speech_text = re.sub(r'\$.+?\$', ' ', speech_text)
            speech_text = speech_text.replace('\\', '').replace('{', '').replace('}', '')
            
            polly_response = polly.synthesize_speech(
                Text=speech_text[:3000],
                OutputFormat='mp3',
                VoiceId='Joanna',
                Engine='neural'
            )
            
            audio_stream = polly_response['AudioStream'].read()
            st.audio(audio_stream, format='audio/mp3')
            logger.info("Speech generated")
            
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