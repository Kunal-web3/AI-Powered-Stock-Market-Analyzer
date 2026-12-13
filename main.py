
import json
import os
import time
from uuid import uuid4
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from langfuse import Langfuse
from langchain_core.messages import HumanMessage

from MarketInsight.components.agent import agent
from MarketInsight.utils.logger import get_logger


logger = get_logger(__name__)

app = FastAPI()


class AgentInterfaceRequest(BaseModel):
    threadId: str
    runId: str | None = None
    messages: list[dict[str, Any]]

    model_config = ConfigDict(extra="ignore")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


langfuse = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST")
)


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "Service is running"
    }


@app.post("/api/chat")
async def chat(request: AgentInterfaceRequest):

    # Get the latest user message from AgentInterface history
    last_user_message = next(
        (
            message
            for message in reversed(request.messages)
            if message.get("role") == "user"
        ),
        None
    )

    if last_user_message is None:
        raise HTTPException(
            status_code=400,
            detail="No user message found."
        )

    run_id = request.runId or str(uuid4())

    user_message = HumanMessage(
        content=last_user_message.get("content", ""),
        id=f"user-{run_id}"
    )

    graph_input = {
        "messages": [user_message],
        "response_id": run_id
    }

    config = {
        "configurable": {
            "thread_id": request.threadId
        }
    }

    async def generate():

        created = int(time.time())
        completion_id = f"chatcmpl-{run_id}"
        full_response = ""

        def make_chunk(delta, finish_reason=None):
            return {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": "market-insight",
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": finish_reason
                    }
                ]
            }

        def sse(data):
            return f"data: {json.dumps(data, default=str)}\n\n"

        # Start assistant response
        yield sse(
            make_chunk({"role": "assistant"})
        )

        try:

            with langfuse.start_as_current_observation(
                as_type="span",
                name="chat-request",
                input=last_user_message.get("content", "")
            ) as span:

                span.update(
                    metadata={"user_id": request.threadId}
                )

                with langfuse.start_as_current_observation(
                    as_type="generation",
                    name="agent-stream",
                    model="market-insight",
                    input=last_user_message.get("content", "")
                ) as generation:

                    async for message_chunk, metadata in agent.astream(
                        graph_input,
                        config=config,
                        stream_mode="messages"
                    ):

                        content = message_chunk.content

                        if isinstance(content, str):
                            text_content = content

                        elif isinstance(content, list):
                            text_content = "".join(
                                block.get("text", "")
                                for block in content
                                if isinstance(block, dict)
                                and block.get("type") == "text"
                            )

                        else:
                            text_content = ""

                        if text_content:
                            full_response += text_content

                            yield sse(
                                make_chunk(
                                    {"content": text_content}
                                )
                            )

                    generation.update(
                        output=full_response
                    )

                span.update(
                    output="Request completed successfully"
                )

        except Exception:
            logger.exception("Error in chat streaming")

            error_text = (
                "MarketInsight could not complete this request. "
                "Please check the backend logs."
            )

            full_response += error_text

            yield sse(
                make_chunk({"content": error_text})
            )

        # Finish assistant response
        yield sse(
            make_chunk({}, finish_reason="stop")
        )

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "cache-control": "no-cache, no-transform",
            "connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


if __name__ == "__main__":

    logger.info("App Initiated Successfully")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )
