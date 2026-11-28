from dotenv import load_dotenv
load_dotenv()
from langchain_openai import ChatOpenAI
from core.graph.state import IntentDecision
from core.graph.classify import CLASSIFIER_MODEL, CLASSIFY_PROMPT


llm = ChatOpenAI(model=CLASSIFIER_MODEL, temperature=0).with_structured_output(IntentDecision, method="function_calling",include_raw=True)
for i in range(5):
    result = llm.invoke(CLASSIFY_PROMPT.format(transcript="User: How many jobs in Toronto require Python?"))
    print(result)
    print('-'* 20)
