import warnings
import logging

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.ERROR)

from rich.console import Console
from rich.panel import Panel
from rich.box import HEAVY, HEAVY_EDGE

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


def print_banner(console: Console) -> None:
    company_panel = Panel.fit(
        " Kalpit Private Limited ",
        border_style="cyan",
        box=HEAVY_EDGE,
        padding=(1, 6),
    )

    title_panel = Panel.fit(
        " AmbedkarGPT – Intern Task ",
        border_style="magenta",
        box=HEAVY_EDGE,
        padding=(1, 4),
    )

    subtitle_panel = Panel.fit(
        " Local RAG • LangChain • Chroma • Ollama ",
        border_style="green",
        box=HEAVY_EDGE,
        padding=(0, 2),
    )

    console.print(company_panel)
    console.print(title_panel)
    console.print(subtitle_panel)


def build_qa_chain(console: Console) -> RetrievalQA:
    console.print("\n[bold cyan]Loading speech and building RAG system...[/bold cyan]")

    loader = TextLoader("speech.txt", encoding="utf-8")
    documents = loader.load()

    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=300,
        chunk_overlap=50,
        length_function=len,
    )
    chunks = splitter.split_documents(documents)

    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    except Exception as e:
        console.print(
            Panel.fit(
                f"Failed to load embeddings model.\n\nDetails:\n{e}",
                title="Error",
                border_style="red",
                box=HEAVY_EDGE,
            )
        )
        raise

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db",
    )

    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    template = """
You answer questions ONLY using the provided context from Ambedkar's speech.
If the context does not contain the answer, say:
"I cannot answer that from the given speech."

<CONTEXT>
{context}
</CONTEXT>

Question: {question}
Answer:
""".strip()

    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"],
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=Ollama(model="mistral"),
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False,
        chain_type_kwargs={"prompt": prompt},
    )

    console.print("[green]RAG system ready.[/green]")
    return qa_chain


def main() -> None:
    console = Console()
    print_banner(console)

    try:
        qa_chain = build_qa_chain(console)
    except Exception:
        return

    console.print("\n[bold green]Ready! Ask about Ambedkar's speech.[/bold green]")
    console.print("[dim]Type 'exit' to quit.[/dim]")

    while True:
        query = console.input(
            "\n[bold cyan]Your question[/bold cyan] [dim](or 'exit' to quit)[/dim]: "
        ).strip()

        if query.lower() in {"exit", "quit", "q"}:
            console.print("\n[green]Goodbye![/green]")
            break

        if not query:
            continue

        console.print("\n[bold yellow][*] Thinking...[/bold yellow]")

        try:
            result = qa_chain.invoke({"query": query})
        except Exception as e:
            console.print(
                Panel.fit(
                    f"Something went wrong while generating the answer.\n\nDetails:\n{e}",
                    title="Error",
                    border_style="red",
                    box=HEAVY_EDGE,
                )
            )
            continue

        answer = (result.get("result") or "").strip()
        if not answer:
            answer = "I cannot answer that from the given speech."

        answer_panel = Panel.fit(
            f"\n{answer}\n",
            title="Answer",
            border_style="bright_magenta",
            box=HEAVY,
        )
        console.print(answer_panel)


if __name__ == "__main__":
    main()
