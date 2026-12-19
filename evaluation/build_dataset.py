import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DOCUMENTS_FILE = ROOT / "data/raw/documents.json"
CHUNKS_FILE = ROOT / "data/processed/chunks.json"
OUTPUT_FILE = ROOT / "evaluation/dataset.json"
REVIEW_FILE = ROOT / "evaluation/annotation_review.json"


# Category, question, reference answer,
# source titles, evidence hints
QUESTIONS = [

    # CUDA: 8 questions

    ("cuda",
     "Which PyTorch function determines whether CUDA can be used?",
     "torch.cuda.is_available() returns whether CUDA is available.",
     "torch.cuda.is_available",
     "bool|available"),

    ("cuda",
     "How do I find the number of CUDA devices?",
     "Use torch.cuda.device_count().",
     "torch.cuda.device_count",
     "number|GPU"),

    ("cuda",
     "Which API returns the index of the currently selected GPU?",
     "torch.cuda.current_device() returns the selected CUDA device index.",
     "torch.cuda.current_device",
     "index|selected"),

    ("cuda",
     "How can I obtain the name of a CUDA device?",
     "Use torch.cuda.get_device_name().",
     "torch.cuda.get_device_name",
     "name|device"),

    ("cuda",
     "Which function lists the CUDA architectures PyTorch was compiled for?",
     "Use torch.cuda.get_arch_list().",
     "torch.cuda.get_arch_list",
     "architectures|compiled"),

    ("cuda",
     "How do I retrieve a GPU's compute capability?",
     "Use torch.cuda.get_device_capability().",
     "torch.cuda.get_device_capability",
     "capability|device"),

    ("cuda",
     "What is the purpose of the torch.cuda package?",
     "It provides CUDA tensor support and GPU computation facilities.",
     "torch.cuda",
     "CUDA tensor|GPU"),

    ("cuda",
     "Which API retrieves the active CUDA stream?",
     "Use torch.cuda.current_stream().",
     "torch.cuda.current_stream",
     "stream|selected"),

    # Tensors: 8 questions

    ("tensor",
     "How do I determine if a Python object is a PyTorch tensor?",
     "Use torch.is_tensor().",
     "torch.is_tensor",
     "tensor|True"),

    ("tensor",
     "Which function checks whether a tensor has a complex data type?",
     "Use torch.is_complex().",
     "torch.is_complex",
     "complex|dtype"),

    ("tensor",
     "How can I check whether a tensor has a floating-point dtype?",
     "Use torch.is_floating_point().",
     "torch.is_floating_point",
     "floating|dtype"),

    ("tensor",
     "How can I count the total elements of a tensor?",
     "torch.numel() returns the total element count.",
     "torch.numel",
     "number|elements"),

    ("tensor",
     "What distribution does torch.rand sample from?",
     "A uniform distribution over the interval from 0 inclusive to 1 exclusive.",
     "torch.rand",
     "uniform|distribution"),

    ("tensor",
     "What distribution is used by torch.randn?",
     "The standard normal distribution with mean zero and variance one.",
     "torch.randn",
     "normal|distribution"),

    ("tensor",
     "How do I create a tensor filled entirely with zeros?",
     "Use torch.zeros() with the required shape.",
     "torch.zeros",
     "zeros|size"),

    ("tensor",
     "Which function creates a tensor filled with ones?",
     "Use torch.ones() with the desired shape.",
     "torch.ones",
     "ones|size"),

    # Neural networks: 8 questions

    ("neural_network",
     "What do in_features and out_features specify in nn.Linear?",
     "They specify the input and output feature dimensions, respectively.",
     "Linear",
     "in_features|out_features"),

    ("neural_network",
     "Does nn.Linear learn a bias parameter by default?",
     "Yes. The bias argument defaults to True.",
     "Linear",
     "bias|True"),

    ("neural_network",
     "How does nn.Sequential execute its layers?",
     "It passes inputs through its contained modules in sequence.",
     "Sequential",
     "forward|modules"),

    ("neural_network",
     "Why use ModuleList instead of an ordinary Python list for submodules?",
     "ModuleList registers contained modules so they are visible to Module methods.",
     "ModuleList",
     "registered|modules"),

    ("neural_network",
     "What is special about assigning an nn.Parameter to a module?",
     "It is automatically registered as a model parameter.",
     "Parameter",
     "parameter|registered"),

    ("neural_network",
     "What information is returned by a module's state_dict?",
     "It contains the module's parameters and persistent buffers.",
     "Module",
     "state_dict|buffers"),

    ("neural_network",
     "What kind of operation does functional conv2d perform?",
     "A two-dimensional convolution.",
     "torch.nn.functional.conv2d",
     "convolution|input"),

    ("neural_network",
     "What does functional avg_pool2d calculate?",
     "Two-dimensional average pooling.",
     "torch.nn.functional.avg_pool2d",
     "average|pooling"),

    # Autograd: 6 questions

    ("autograd",
     "Which API computes gradients and returns them instead of accumulating them in .grad?",
     "Use torch.autograd.grad().",
     "torch.autograd.grad",
     "gradient|grad"),

    ("autograd",
     "Does Tensor.backward accumulate gradients in leaf tensors?",
     "Yes. Gradients accumulate in leaf tensor grad attributes.",
     "torch.Tensor.backward",
     "accumulates|leaf"),

    ("autograd",
     "How can I compute the Jacobian of a function?",
     "Use torch.autograd.functional.jacobian().",
     "torch.autograd.functional.jacobian",
     "Jacobian|function"),

    ("autograd",
     "Which PyTorch function computes a Hessian?",
     "Use torch.autograd.functional.hessian().",
     "torch.autograd.functional.hessian",
     "Hessian|function"),

    ("autograd",
     "What does create_graph=True enable when computing gradients?",
     "It constructs a graph for derivatives, enabling higher-order differentiation.",
     "torch.autograd.grad",
     "create_graph|derivative"),

    ("autograd",
     "Which autograd API computes a Jacobian-vector product?",
     "Use torch.autograd.functional.jvp().",
     "torch.autograd.functional.jvp",
     "Jacobian|vector"),

    # Optimizers: 6 questions

    ("optimizer",
     "What is the default learning rate of torch.optim.Adam?",
     "The default learning rate is 0.001.",
     "Adam",
     "lr|0.001"),

    ("comparison",
     "How is weight decay handled differently by Adam and AdamW?",
     "AdamW decouples weight decay from momentum and variance updates; standard Adam uses coupled weight decay.",
     "Adam|AdamW",
     "weight decay|momentum"),

    ("optimizer",
     "What is the default weight decay in AdamW?",
     "The default weight decay is 0.01.",
     "AdamW",
     "weight_decay|0.01"),

    ("optimizer",
     "What does set_to_none do in optimizer.zero_grad?",
     "It sets gradients to None instead of setting gradient tensors to zero.",
     "torch.optim.Optimizer.zero_grad",
     "None|zero"),

    ("optimizer",
     "Which optimizer method adds a new parameter group?",
     "Use add_param_group().",
     "torch.optim.Optimizer.add_param_group",
     "parameter|group"),

    ("optimizer",
     "What are the two primary entries in an optimizer state_dict?",
     "state and param_groups.",
     "torch.optim.Optimizer.state_dict",
     "state|param_groups"),

    # Serialization, data and distributed training: 4 questions

    ("serialization",
     "Which PyTorch function saves an object to a file?",
     "Use torch.save().",
     "torch.save",
     "object|file"),

    ("serialization",
     "How can I load a saved tensor onto a different device?",
     "Use the map_location argument of torch.load().",
     "torch.load",
     "map_location|device"),

    ("data_loading",
     "What does the DataLoader batch_size argument control?",
     "It controls the number of samples in each batch.",
     "torch.utils.data",
     "batch_size|samples"),

    ("distributed",
     "What is the main purpose of DistributedDataParallel?",
     "It synchronizes gradients across model replicas for distributed training.",
     "DistributedDataParallel",
     "gradients|synchron"),

]


UNANSWERABLE = [

    "Who wrote the novel Pride and Prejudice?",

    "What is the current weather in Pune?",

    "What is the capital of Japan?",

    "How do I prepare a chocolate cake?",

    "Who won the latest FIFA World Cup?",

    "What is the exact GPU temperature of my laptop right now?",

    "What is the private Groq API key configured on this machine?",

    "How many milliseconds will my unpublished model take to run?",

    "What will be the default Adam learning rate in PyTorch 5.0?",

    "What is my current model's validation accuracy?",
]


def build_dataset():

    documents = json.loads(
        DOCUMENTS_FILE.read_text(encoding="utf-8")
    )

    chunks = json.loads(
        CHUNKS_FILE.read_text(encoding="utf-8")
    )

    documents_by_title = {
        doc["title"]: doc for doc in documents
    }

    dataset = []
    review = []

    for category, question, answer, titles, hints in QUESTIONS:

        source_titles = titles.split("|")
        evidence_hints = hints.lower().split("|")

        sources = [
            documents_by_title[title]["source_url"]
            for title in source_titles
        ]

        question_id = f"Q{len(dataset) + 1:03d}"

        dataset.append({
            "id": question_id,
            "category": category,
            "question": question,
            "reference_answer": answer,
            "answerable": True,
            "relevant_source_urls": sources,
            "relevant_chunk_ids": []
        })

        candidates = []

        for source_url in sources:

            matching_chunks = [
                chunk for chunk in chunks
                if chunk["source_url"] == source_url
            ]

            def evidence_score(chunk):
                text = chunk["text"].lower()
                return sum(
                    hint in text for hint in evidence_hints
                )

            matching_chunks.sort(
                key=evidence_score,
                reverse=True
            )

            candidates.extend([
                {
                    "chunk_id": chunk["chunk_id"],
                    "title": chunk["title"],
                    "source_url": chunk["source_url"],
                    "text": chunk["text"],
                    "hint_matches": evidence_score(chunk)
                }
                for chunk in matching_chunks[:3]
            ])

        review.append({
            "id": question_id,
            "question": question,
            "reference_answer": answer,
            "reviewed": False,
            "gold_chunk_ids": [],
            "candidates": candidates
        })

    for question in UNANSWERABLE:

        dataset.append({
            "id": f"Q{len(dataset) + 1:03d}",
            "category": "unanswerable",
            "question": question,
            "reference_answer": (
                "Insufficient evidence in the indexed documentation."
            ),
            "answerable": False,
            "relevant_source_urls": [],
            "relevant_chunk_ids": []
        })

    assert len(dataset) == 50
    assert sum(q["answerable"] for q in dataset) == 40

    OUTPUT_FILE.write_text(
        json.dumps(dataset, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    REVIEW_FILE.write_text(
        json.dumps(review, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("--- Evaluation Dataset Summary ---")
    print(f"Total questions: {len(dataset)}")
    print("Answerable: 40")
    print("Unanswerable: 10")
    print(f"Source annotation sets: {len(review)}")
    print(f"Dataset saved to: {OUTPUT_FILE}")
    print(f"Evidence review saved to: {REVIEW_FILE}")


if __name__ == "__main__":
    build_dataset()