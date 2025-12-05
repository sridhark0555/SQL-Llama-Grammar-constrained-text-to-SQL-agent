"""
LangChain SQL Agent with Outlines Grammar Constraints
"""

from typing import Optional, Dict, Any, List
from langchain.agents import create_sql_agent
from langchain.agents.agent_toolkits import SQLDatabaseToolkit
from langchain.sql_database import SQLDatabase
from langchain.llms.base import LLM
from langchain.callbacks.manager import CallbackManagerForLLMRun
from pydantic import Field

from grammar_constraints import SQLGrammarConstraint, create_grammar_constraint


class GrammarConstrainedLLM(LLM):
    """LangChain LLM wrapper with Outlines grammar constraints"""
    
    grammar_constraint: SQLGrammarConstraint = Field(...)
    temperature: float = 0.1
    max_tokens: int = 512
    top_p: float = 0.95
    
    @property
    def _llm_type(self) -> str:
        return "grammar_constrained_llm"
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Generate text with grammar constraints"""
        return self.grammar_constraint.generate(
            prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )


class SQLAgent:
    """SQL Agent with grammar-constrained generation"""
    
    def __init__(
        self,
        model_path: str,
        database_url: str,
        use_grammar_constraints: bool = True,
        temperature: float = 0.1,
        max_tokens: int = 512,
        device: str = "cuda"
    ):
        """
        Initialize SQL Agent
        
        Args:
            model_path: Path to fine-tuned model
            database_url: Database connection URL
            use_grammar_constraints: Whether to use grammar constraints
            temperature: Generation temperature
            max_tokens: Maximum tokens to generate
            device: Device to run on
        """
        self.model_path = model_path
        self.database_url = database_url
        self.use_grammar_constraints = use_grammar_constraints
        
        # Initialize database connection
        self.db = SQLDatabase.from_uri(database_url)
        
        # Initialize grammar constraint if enabled
        if use_grammar_constraints:
            grammar_constraint = create_grammar_constraint(model_path, device)
            self.llm = GrammarConstrainedLLM(
                grammar_constraint=grammar_constraint,
                temperature=temperature,
                max_tokens=max_tokens
            )
        else:
            # Fallback to standard LLM (would need to implement)
            raise NotImplementedError("Non-constrained LLM not implemented")
        
        # Create SQL toolkit
        toolkit = SQLDatabaseToolkit(db=self.db, llm=self.llm)
        
        # Create SQL agent
        self.agent = create_sql_agent(
            llm=self.llm,
            toolkit=toolkit,
            verbose=True,
            handle_parsing_errors=True
        )
    
    def run(self, query: str) -> Dict[str, Any]:
        """
        Run a natural language query and return SQL result
        
        Args:
            query: Natural language question
        
        Returns:
            Dictionary with SQL query and result
        """
        try:
            result = self.agent.run(query)
            return {
                "query": query,
                "result": result,
                "success": True
            }
        except Exception as e:
            return {
                "query": query,
                "error": str(e),
                "success": False
            }
    
    def generate_sql(self, query: str) -> str:
        """
        Generate SQL query from natural language (without execution)
        
        Args:
            query: Natural language question
        
        Returns:
            Generated SQL query
        """
        # Format prompt for SQL generation
        prompt = f"""Given the following question, generate a SQL query:

Question: {query}

SQL Query:"""
        
        sql = self.llm._call(prompt)
        return sql.strip()

