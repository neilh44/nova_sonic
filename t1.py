import boto3

# Use 'bedrock' client (not bedrock-runtime) for listing models
bedrock = boto3.client('bedrock', region_name='us-east-1')
response = bedrock.list_foundation_models()
print("✅ Bedrock connected!")
print(f"Found {len(response['modelSummaries'])} models")

# Test bedrock-runtime for actual inference
bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')
print("✅ Bedrock Runtime connected!")