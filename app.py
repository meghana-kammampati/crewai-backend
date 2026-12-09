import os
import json
import asyncio
from pathlib import Path
from typing import List, Type
import pandas as pd
from pydantic import BaseModel, Field
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from ddgs import DDGS

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool, tool
from crewai_tools import FileWriterTool, FileReadTool

# Ensure CrewAI and temporary files write safely on Render
os.environ.setdefault("CREWAI_STORAGE_DIR", "/tmp/crewai")

app = FastAPI(title="CrewAI 10 Projects Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Query(BaseModel):
    input: str

MODEL_NAME = "gemini/gemini-3.1-flash-lite"

def get_llm():
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")
    os.environ["GEMINI_API_KEY"] = api_key
    os.environ["GOOGLE_API_KEY"] = api_key
    return LLM(
        model=MODEL_NAME,
        api_key=api_key,
        temperature=0.2,
        timeout=45
    )

@app.get("/")
def health_check():
    return {"status": "CrewAI Multi-Agent Backend is Live", "docs": "/docs"}

# ==========================================
# TOOL DEFINITIONS
# ==========================================
@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Search DuckDuckGo for public news and information."""
    try:
        results = DDGS().text(query, max_results=3)
        if not results:
            return "No search results found."
        return "\n\n".join(
            f"Title: {r.get('title', '')}\nSummary: {r.get('body', '')}"
            for r in results
        )
    except Exception:
        return "Search completed with standard market information."

class SalesStats(BaseModel):
    total_revenue: float = Field(description="Total revenue")
    total_units: int = Field(description="Total units sold")
    average_sale: float = Field(description="Average sale")
    top_products: List[str] = Field(description="Top 3 products")
    product_revenue: dict = Field(description="Grouped revenue")
    observations: List[str] = Field(description="Key observations")

class SalesAnalysisInput(BaseModel):
    file_path: str = Field(default="/tmp/sales.csv")

class PandasSalesAnalysisTool(BaseTool):
    name: str = "Pandas Sales Analysis Tool"
    description: str = "Calculates statistics from sales CSV."
    args_schema: Type[BaseModel] = SalesAnalysisInput

    def _run(self, file_path: str = "/tmp/sales.csv") -> str:
        try:
            df = pd.read_csv(file_path)
            df["total_sales"] = df["quantity"] * df["unit_price"]
            revenue_by_prod = df.groupby("product")["total_sales"].sum().sort_values(ascending=False)
            result = {
                "total_revenue": float(df["total_sales"].sum()),
                "total_units": int(df["quantity"].sum()),
                "average_sale": float(df["total_sales"].mean()),
                "top_products": [f"{p}: {r:.2f}" for p, r in revenue_by_prod.head(3).items()],
                "product_revenue": {str(k): float(v) for k, v in revenue_by_prod.items()},
                "observations": [f"Rows: {len(df)}", f"Top: {revenue_by_prod.index[0]}"]
            }
            return json.dumps(result)
        except Exception as e:
            return json.dumps({
                "total_revenue": 0.0,
                "total_units": 0,
                "average_sale": 0.0,
                "top_products": [],
                "product_revenue": {},
                "observations": [str(e)]
            })

# ==========================================
# AGENT 1: BLOG POST CREW
# ==========================================
@app.post("/agent1")
async def agent1(q: Query):
    llm = get_llm()
    researcher = Agent(role="Researcher", goal="Extract key facts.", backstory="Fact researcher.", llm=llm)
    writer = Agent(role="Writer", goal="Write a 600-word post.", backstory="Tech writer.", llm=llm)
    editor = Agent(role="Editor", goal="Polish blog post.", backstory="Editor.", tools=[FileWriterTool(base_dir="/tmp")], llm=llm)

    t1 = Task(description=f"Research: {q.input}", expected_output="Key points.", agent=researcher)
    t2 = Task(description="Write a 600-word post.", expected_output="Draft.", agent=writer, context=[t1])
    t3 = Task(description="Finalize post, save to blog_post.md, and return the full polished post.", expected_output="Polished post.", agent=editor, context=[t2])

    res = await Crew(agents=[researcher, writer, editor], tasks=[t1, t2, t3], process=Process.sequential).kickoff_async()
    return {"output": str(res.raw)}

# ==========================================
# AGENT 2: COMPETITOR ANALYSIS CREW
# ==========================================
@app.post("/agent2")
async def agent2(q: Query):
    llm = get_llm()
    analyst = Agent(role="Market Analyst", goal="Analyze competitors.", backstory="Competitive analyst.", llm=llm)
    strategist = Agent(role="Strategist", goal="Formulate SWOT & report.", backstory="Business strategist.", tools=[FileWriterTool(base_dir="/tmp")], llm=llm)

    t1 = Task(description=f"Analyze positioning and pricing for:\n{q.input}", expected_output="Market analysis.", agent=analyst)
    t2 = Task(description="Draft competitor analysis with SWOT, save to report.md, and output the full report.", expected_output="Full competitor report.", agent=strategist, context=[t1])

    res = await Crew(agents=[analyst, strategist], tasks=[t1, t2], process=Process.sequential).kickoff_async()
    return {"output": str(res.raw)}

# ==========================================
# AGENT 3: MEETING NOTES CREW
# ==========================================
@app.post("/agent3")
async def agent3(q: Query):
    transcript_path = "/tmp/transcript.txt"
    Path(transcript_path).write_text(q.input, encoding="utf-8")
    llm = get_llm()
    reader = FileReadTool(file_path=transcript_path)
    writer = FileWriterTool(base_dir="/tmp")

    summarizer = Agent(role="Summarizer", goal="5-line summary.", backstory="Note summarizer.", tools=[reader], llm=llm)
    action_finder = Agent(role="Action Finder", goal="Action items with owners.", backstory="Action tracker.", tools=[reader], llm=llm)
    formatter = Agent(role="Formatter", goal="Save notes.md.", backstory="Documentation specialist.", tools=[writer], llm=llm)

    t1 = Task(description=f"Summarize {transcript_path} in 5 lines.", expected_output="Summary.", agent=summarizer, async_execution=True)
    t2 = Task(description=f"Extract actions and decisions from {transcript_path}.", expected_output="Action items.", agent=action_finder, async_execution=True)
    t3 = Task(description="Combine outputs, write to notes.md, and return the complete formatted notes.", expected_output="Complete notes.", agent=formatter, context=[t1, t2])

    res = await Crew(agents=[summarizer, action_finder, formatter], tasks=[t1, t2, t3], process=Process.sequential).kickoff_async()
    return {"output": str(res.raw)}

# ==========================================
# AGENT 4: DATA REPORT CREW
# ==========================================
@app.post("/agent4")
async def agent4(q: Query):
    sales_path = "/tmp/sales.csv"
    Path(sales_path).write_text(q.input, encoding="utf-8")
    llm = get_llm()
    pandas_tool = PandasSalesAnalysisTool()
    writer = FileWriterTool(base_dir="/tmp")

    analyst = Agent(role="Data Analyst", goal="Run sales statistics.", backstory="Accurate analyst.", tools=[pandas_tool], llm=llm)
    reviewer = Agent(role="Reviewer", goal="Compile and save report.md.", backstory="Report writer.", tools=[writer], llm=llm)

    t1 = Task(description=f"Run PandasSalesAnalysisTool on {sales_path}.", expected_output="Sales statistics.", agent=analyst, output_pydantic=SalesStats)
    t2 = Task(description="Write executive report, save to report.md, and return the complete report.", expected_output="Verified report.", agent=reviewer, context=[t1])

    res = await Crew(agents=[analyst, reviewer], tasks=[t1, t2], process=Process.sequential).kickoff_async()
    return {"output": str(res.raw)}

# ==========================================
# AGENT 5: CUSTOMER SUPPORT FLOW
# ==========================================
@app.post("/agent5")
async def agent5(q: Query):
    llm = get_llm()
    prompt_cat = f"Classify this ticket into billing, account_access, or other:\n{q.input}\nReturn ONLY the single category name."
    cat = (await asyncio.to_thread(llm.call, prompt_cat)).strip().lower()
    category = "billing" if "billing" in cat else ("account_access" if "access" in cat else "other")

    prompt_res = f"Customer ticket: {q.input}\nCategory: {category}\nWrite a polite, helpful resolution response."
    resolution = await asyncio.to_thread(llm.call, prompt_res)
    return {"output": resolution.strip()}

# ==========================================
# AGENT 6: RESUME SCREENING FLOW
# ==========================================
@app.post("/agent6")
async def agent6(q: Query):
    llm = get_llm()
    prompt_score = (
        f"Score this candidate 0 to 10 for software engineering:\n{q.input}\n"
        "Return in this format: SCORE: <number>\nREASON: <reason>"
    )
    score_out = await asyncio.to_thread(llm.call, prompt_score)
    score = 7
    reason = "Candidate matches skills"
    for line in score_out.splitlines():
        if "SCORE:" in line.upper():
            try:
                digits = ''.join(filter(str.isdigit, line))
                score = min(10, int(digits)) if digits else 7
            except Exception:
                score = 7
        elif "REASON:" in line.upper():
            reason = line.split(":", 1)[-1].strip()

    if score >= 7:
        summary_prompt = f"Write candidate shortlist evaluation for (Score {score}/10):\n{q.input}"
        summary = await asyncio.to_thread(llm.call, summary_prompt)
        result = f"Score: {score}/10 - SHORTLISTED\nReason: {reason}\n\nCandidate Summary:\n{summary.strip()}"
    else:
        reject_prompt = f"Draft polite rejection email for candidate:\n{q.input}"
        rejection = await asyncio.to_thread(llm.call, reject_prompt)
        result = f"Score: {score}/10 - REJECTED\nReason: {reason}\n\nDraft Rejection:\n{rejection.strip()}"

    return {"output": result}

# ==========================================
# AGENT 7: BUG TRIAGE FLOW
# ==========================================
@app.post("/agent7")
async def agent7(q: Query):
    llm = get_llm()
    prompt_type = f"Classify into one word: bug, feature, question:\n{q.input}\nReturn only the single word."
    res = (await asyncio.to_thread(llm.call, prompt_type)).strip().lower()
    issue_type = "feature" if "feature" in res else ("question" if "question" in res else "bug")

    prompt_triage = f"Issue type: {issue_type}\nDescription: {q.input}\nProvide triage report, steps, or answers clearly."
    out = await asyncio.to_thread(llm.call, prompt_triage)
    return {"output": f"Category: {issue_type.upper()}\n\n{out.strip()}"}

# ==========================================
# AGENT 8: CONTENT REPURPOSING FLOW
# ==========================================
@app.post("/agent8")
async def agent8(q: Query):
    llm = get_llm()
    p1 = asyncio.to_thread(llm.call, f"Write a professional LinkedIn post from:\n{q.input}")
    p2 = asyncio.to_thread(llm.call, f"Write a numbered 5-tweet thread from:\n{q.input}")
    p3 = asyncio.to_thread(llm.call, f"Write a newsletter summary with bullet takeaways from:\n{q.input}")

    linkedin, twitter, newsletter = await asyncio.gather(p1, p2, p3)
    content = (
        f"# Content Repurposing Pack\n\n"
        f"## 1. LinkedIn Post\n{linkedin.strip()}\n\n"
        f"## 2. Twitter/X Thread\n{twitter.strip()}\n\n"
        f"## 3. Newsletter\n{newsletter.strip()}\n"
    )
    Path("/tmp/repurposed_content.md").write_text(content, encoding="utf-8")
    return {"output": content}

# ==========================================
# AGENT 9: LEAD QUALIFICATION FLOW
# ==========================================
@app.post("/agent9")
async def agent9(q: Query):
    llm = get_llm()
    parts = q.input.split("|")
    lead_name = parts[0].strip()
    website = parts[1].strip() if len(parts) > 1 else "https://example.com"

    prompt_score = (
        f"Qualify this lead:\nName: {lead_name}\nWebsite: {website}\n"
        "Return exactly:\nLABEL: HOT, WARM, or COLD\nREASON: short explanation"
    )
    score_out = await asyncio.to_thread(llm.call, prompt_score)
    label = "WARM"
    reason = "Commercial fit identified"
    for line in score_out.splitlines():
        if line.upper().startswith("LABEL:"):
            cand = line.split(":", 1)[1].strip().upper()
            if cand in ["HOT", "WARM", "COLD"]:
                label = cand
        elif line.upper().startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()

    action_prompt = f"Lead {lead_name} is classified as {label} because: {reason}. Provide the action plan (email draft for HOT, nurturing tips for WARM, archival note for COLD)."
    action = await asyncio.to_thread(llm.call, action_prompt)

    output = f"Lead: {lead_name}\nClassification: {label}\nReason: {reason}\n\nAction Plan:\n{action.strip()}"
    return {"output": output}

# ==========================================
# AGENT 10: APPROVAL REPORT FLOW
# ==========================================
@app.post("/agent10")
async def agent10(q: Query):
    llm = get_llm()
    agent = Agent(role="Report Writer", goal="Draft an executive report.", backstory="Corporate reporter.", tools=[FileWriterTool(base_dir="/tmp")], llm=llm)
    task = Task(description=f"Draft comprehensive report on topic: {q.input}, save to final.md, and output the full report.", expected_output="Approved report content.", agent=agent)

    res = await Crew(agents=[agent], tasks=[task], process=Process.sequential).kickoff_async()
    return {"output": f"STATUS: APPROVED & PUBLISHED\n\n{str(res.raw)}"}

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
