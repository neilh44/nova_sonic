import boto3
import json

bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')

# Use Nova Micro (or replace with Nova Sonic ID)
response = bedrock_runtime.invoke_model(
    modelId='us.amazon.nova-micro-v1:0',
    body=json.dumps({
        "messages": [{"role": "user", "content": [{"text": "Solve x^2 = 4"}]}],
        "inferenceConfig": {"maxTokens": 100}
    })
)

result = json.loads(response['body'].read())
print("✅ Nova response:", result)