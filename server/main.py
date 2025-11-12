from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from middlewares.exception_handlers import catch_exception_middleware
app = fastAPI(title="MedCo",description = "API for AI Medical Assistant Chatbot")

#Cors Setup

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials = ["*"],
    allow_methods = ["*"],
    allow_headers=["*"]
)


#middleware exception handlers

app.middleware("http")(catch_exception_middleware)

#routers

#1. upload docs

#2. asking query