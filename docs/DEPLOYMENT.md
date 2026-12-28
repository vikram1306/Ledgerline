# Deployment & Execution Guide

This project is designed **Local-First (Zero-Cloud Required)** and **Cloud-Ready (AWS / GCP / Azure)**.

---

## 1. Local Mode (No Cloud Account or API Keys Required)

Every component—data ingestion, ML training, portfolio optimization, backtesting, Streamlit UI, CLI, and the AI Financial Advisor chatbot—runs 100% locally out of the box.

```bash
pip install -r requirements.txt

# Option A: Interactive Web Dashboard
streamlit run app.py

# Option B: CLI & Interactive Chatbot
python cli.py --capital 100000 --risk moderate --chat

# Option C: Test Serverless Handlers Locally
python cloud/aws_lambda/lambda_function.py
python cloud/gcp_cloud_function/main.py
```

### Enabling Optional Cloud Keys
You can provide keys in **any** of three ways without changing code:
1. **`.env` file**: Copy `.env.example` to `.env` and fill in only the keys you want to use.
2. **Streamlit UI**: Select **Cloud-Enhanced (Enter Optional Keys)** in the sidebar.
3. **CLI Prompt**: Run `python cli.py --ask-keys --chat`.

---

## 2. AWS Deployment (Lambda + API Gateway + AWS Lex V2)

1. **Package the Lambda Deployment**:
   ```bash
   mkdir package
   pip install -r requirements.txt -t package/
   cp -r src cloud data package/
   cd package && zip -r ../robo_advisor_lambda.zip .
   ```
2. **Create Lambda Function**:
   - Runtime: `Python 3.11`
   - Handler: `cloud.aws_lambda.lambda_function.lambda_handler`
   - Memory: `1024 MB`+, Timeout: `30s`
3. **Expose via API Gateway**:
   - Create an HTTP API (`POST /optimize`, `POST /execute`, `POST /chat`) targeting the Lambda function.
4. **Connect AWS Lex V2**:
   - Import or create intents matching `cloud/lex_bot_definition.json` (`OptimizePortfolio`, `GetTradingSignal`, `CompareModels`, `PortfolioPerformance`).
   - Enable **Code Hook / Fulfillment** pointing to your Lambda function.
   - Set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_LEX_BOT_ID`, `AWS_LEX_BOT_ALIAS_ID` in `.env` or the UI sidebar to route chat queries through Lex.

---

## 3. Google Cloud Platform Deployment (Cloud Functions + Dialogflow)

1. **Deploy Cloud Function**:
   ```bash
   gcloud functions deploy robo_advisor_http \
     --runtime python311 \
     --trigger-http \
     --allow-unauthenticated \
     --entry-point robo_advisor_http \
     --source . \
     --memory 1024MB
   ```
2. **Connect Google Dialogflow**:
   - Import intents from `cloud/dialogflow_intents.json`.
   - Enable **Fulfillment Webhook** and paste the Cloud Function HTTPS trigger URL.
   - To route local UI/CLI chat through Dialogflow, set `DIALOGFLOW_PROJECT_ID` and `GOOGLE_APPLICATION_CREDENTIALS` in `.env`.

---

## 4. Microsoft Azure Deployment (Azure Functions)

1. **Deploy Azure Function App**:
   - Entrypoint: `cloud/azure_function/function_app.py` (`robo_advisor` HTTP trigger).
   ```bash
   func azure functionapp publish <YOUR_FUNCTION_APP_NAME>
   ```
2. **Connect Azure Bot Service** (optional):
   - Point your Bot Service webhook/endpoint to `https://<YOUR_FUNCTION_APP_NAME>.azurewebsites.net/api/robo_advisor`.
