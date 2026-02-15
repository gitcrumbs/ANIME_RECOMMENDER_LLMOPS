from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_groq import ChatGroq

from src.prompt_template import get_anime_prompt


class AnimeRecommender:
    def __init__(self, retriever, api_key: str, model: str):
        self.retriever = retriever
        self.llm = ChatGroq(api_key=api_key, model=model, temperature=0.7)
        self.prompt = get_anime_prompt()
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.prompt},
        )

    def get_recommendations(self, query: str):
        result = self.qa_chain.invoke({"query": query})
        return result["result"]
