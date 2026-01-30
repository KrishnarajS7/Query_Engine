

# Create FastAPI app
from fastapi import FastAPI
import uvicorn
from backend.api import router

from backend.middleware import setup_middleware


app = FastAPI(title="Query Engine", 
              description="API for querying documents",)

# Setup middleware
setup_middleware(app)

# Include API routes
app.include_router(router)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
