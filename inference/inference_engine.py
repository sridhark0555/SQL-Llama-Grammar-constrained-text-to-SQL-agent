"""
Main Inference Engine for SQL-Llama
"""

import os
import yaml
from typing import Optional, Dict, Any
from pathlib import Path

from sql_agent import SQLAgent
from grammar_constraints import SQLGrammarConstraint, create_grammar_constraint


class SQLInferenceEngine:
    """Main inference engine for SQL generation"""
    
    def __init__(
        self,
        model_path: str,
        database_url: Optional[str] = None,
        config_path: Optional[str] = None,
        use_grammar_constraints: bool = True,
        device: str = "cuda"
    ):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to fine-tuned model
            database_url: Optional database connection URL
            config_path: Optional path to config file
            use_grammar_constraints: Whether to use grammar constraints
            device: Device to run on
        """
        self.model_path = model_path
        self.database_url = database_url
        self.use_grammar_constraints = use_grammar_constraints
        self.device = device
        
        # Load config if provided
        if config_path and Path(config_path).exists():
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = {}
        
        # Initialize grammar constraint
        if use_grammar_constraints:
            self.grammar_constraint = create_grammar_constraint(
                model_path,
                device=device
            )
        else:
            self.grammar_constraint = None
        
        # Initialize SQL agent if database URL provided
        if database_url:
            self.agent = SQLAgent(
                model_path=model_path,
                database_url=database_url,
                use_grammar_constraints=use_grammar_constraints,
                device=device
            )
        else:
            self.agent = None
    
    def generate_sql(
        self,
        question: str,
        schema: Optional[str] = None,
        max_tokens: int = 512
    ) -> str:
        """
        Generate SQL query from natural language question
        
        Args:
            question: Natural language question
            schema: Optional database schema information
            max_tokens: Maximum tokens to generate
        
        Returns:
            Generated SQL query
        """
        # Format prompt
        if schema:
            prompt = f"""Given the following database schema and question, generate a valid SQL query.

Database Schema:
{schema}

Question: {question}

SQL Query:"""
        else:
            prompt = f"""Given the following question, generate a valid SQL query.

Question: {question}

SQL Query:"""
        
        # Generate with grammar constraints
        if self.grammar_constraint:
            sql = self.grammar_constraint.generate(
                prompt,
                max_tokens=max_tokens
            )
        else:
            # Fallback to standard generation (would need model loading)
            raise NotImplementedError("Non-constrained generation requires model loading")
        
        return sql.strip()
    
    def execute_query(self, question: str) -> Dict[str, Any]:
        """
        Execute a natural language query against the database
        
        Args:
            question: Natural language question
        
        Returns:
            Dictionary with query result
        """
        if not self.agent:
            raise ValueError("Database URL not provided. Cannot execute queries.")
        
        return self.agent.run(question)
    
    def validate_sql(self, sql: str) -> bool:
        """
        Validate SQL syntax
        
        Args:
            sql: SQL query to validate
        
        Returns:
            True if valid, False otherwise
        """
        if self.grammar_constraint:
            return self.grammar_constraint.validate_sql(sql)
        return True  # Assume valid if no constraint


def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="SQL Inference Engine")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model")
    parser.add_argument("--database_url", type=str, help="Database connection URL")
    parser.add_argument("--question", type=str, required=True, help="Natural language question")
    parser.add_argument("--config", type=str, help="Path to config file")
    
    args = parser.parse_args()
    
    # Initialize engine
    engine = SQLInferenceEngine(
        model_path=args.model_path,
        database_url=args.database_url,
        config_path=args.config
    )
    
    # Generate SQL
    if args.database_url:
        result = engine.execute_query(args.question)
        print("Result:", result)
    else:
        sql = engine.generate_sql(args.question)
        print("Generated SQL:", sql)


if __name__ == "__main__":
    main()

