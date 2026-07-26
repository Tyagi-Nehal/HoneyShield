# Cloud Deployment Guide

## Option 1: Deploy to Render (Easiest - Recommended)

### Steps:

1. **Go to https://render.com and sign up with GitHub**
   - Click "New +" → "Blueprint"
   - Connect your GitHub account
   - Select the HoneyShield repository

2. **Deploy with render.yaml**
   - Render will automatically detect the `render.yaml` file
   - Click "Create New Blueprint Instance"
   - This will deploy both the API and dashboard

3. **Get your URLs**
   - API: `https://honeyshield-api-xxxx.onrender.com`
   - Dashboard: `https://honeyshield-dashboard-xxxx.onrender.com`

### Cost:
- Free tier available (with some limitations)
- Services may spin down after 15 minutes of inactivity on free tier

---

## Option 2: Deploy to Railway

### Steps:

1. **Go to https://railway.app**
   - Sign up with GitHub
   - Create a new project

2. **Connect your GitHub repository**
   - Select the HoneyShield repo

3. **Create two services:**

   **Service 1: API**
   - Name: `honeyshield-api`
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn src.api.realtime_score:app --host 0.0.0.0 --port $PORT`

   **Service 2: Dashboard**
   - Name: `honeyshield-dashboard`
   - Build command: `pip install -r requirements.txt`
   - Start command: `streamlit run src/dashboard/app.py --server.port=$PORT --server.address=0.0.0.0`

4. **Get your URLs** from the Railway dashboard

### Cost:
- $5/month free credits
- Pay-as-you-go after that

---

## Option 3: Deploy to Heroku (Using Heroku CLI)

### Prerequisites:
- Install Heroku CLI: https://devcenter.heroku.com/articles/heroku-cli
- Login: `heroku login`

### Steps:

1. **Create two Heroku apps:**
   ```bash
   heroku create honeyshield-api
   heroku create honeyshield-dashboard
   ```

2. **Create Procfile for the API:**
   ```
   web: uvicorn src.api.realtime_score:app --host 0.0.0.0 --port $PORT
   ```

3. **Push to Heroku:**
   ```bash
   git push heroku main
   ```

4. **Your URLs will be:**
   - API: `https://honeyshield-api.herokuapp.com`
   - Dashboard: `https://honeyshield-dashboard.herokuapp.com`

### Cost:
- Free tier no longer available (Heroku ended free tier in Nov 2022)
- Starter dyno: $7/month

---

## Option 4: Use Docker + Any Cloud Provider

### Build the Docker image:
```bash
docker build -t honeyshield-api .
```

### Deploy to:
- **Google Cloud Run**: `gcloud run deploy honeyshield-api --image honeyshield-api`
- **AWS ECS**: Push to ECR and create ECS service
- **Azure Container Instances**: `az container create --image honeyshield-api`
- **DigitalOcean App Platform**: Connect GitHub and select Dockerfile

---

## Environment Variables (if needed)

Set these in your cloud platform's environment config:
```
PYTHONUNBUFFERED=1
```

---

## Testing Your Deployment

Once deployed, test the API:
```bash
curl -X GET https://your-api-url/api/v1/health
```

Should return:
```json
{"status": "ok"}
```

---

## Recommended Choice for You

**Render + Streamlit Cloud** (best free option):
1. Deploy API to Render (supports FastAPI)
2. Deploy Dashboard to Streamlit Cloud (native support)
3. Both have free tiers
4. Dashboard will be faster on Streamlit Cloud's infrastructure
