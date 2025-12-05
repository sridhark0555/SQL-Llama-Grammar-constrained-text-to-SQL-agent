"""
SQL Grammar Constraints for Outlines
Defines valid SQL grammar patterns for constrained generation
"""

from outlines import generate
from outlines.models import Transformers
import re


# SQL Grammar Definition (simplified for common patterns)
SQL_GRAMMAR = r"""
start: sql_query

sql_query: select_query | insert_query | update_query | delete_query

select_query: "SELECT" select_list "FROM" table_name [where_clause] [group_by_clause] [order_by_clause] [limit_clause]

select_list: column_name | "*" | select_list "," column_name

where_clause: "WHERE" condition

condition: column_name operator value | condition "AND" condition | condition "OR" condition

operator: "=" | "!=" | "<" | ">" | "<=" | ">=" | "LIKE" | "IN" | "NOT IN"

group_by_clause: "GROUP BY" column_name ["," column_name]*

order_by_clause: "ORDER BY" column_name ["ASC" | "DESC"] ["," column_name ["ASC" | "DESC"]]*

limit_clause: "LIMIT" number

insert_query: "INSERT INTO" table_name "(" column_list ")" "VALUES" "(" value_list ")"

update_query: "UPDATE" table_name "SET" assignment_list [where_clause]

delete_query: "DELETE FROM" table_name [where_clause]

column_name: /[a-zA-Z_][a-zA-Z0-9_.]*/
table_name: /[a-zA-Z_][a-zA-Z0-9_.]*/
value: string | number | "NULL" | "TRUE" | "FALSE"
string: /'[^']*'/
number: /\d+/
column_list: column_name | column_list "," column_name
value_list: value | value_list "," value
assignment_list: column_name "=" value | assignment_list "," column_name "=" value
"""


class SQLGrammarConstraint:
    """SQL Grammar Constraint using Outlines"""
    
    def __init__(self, model):
        """
        Initialize grammar constraint
        
        Args:
            model: The language model (from Transformers or compatible)
        """
        self.model = model
        self.grammar = SQL_GRAMMAR
        
    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> str:
        """
        Generate SQL query with grammar constraints
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            **kwargs: Additional generation parameters
        
        Returns:
            Generated SQL query
        """
        # Create grammar-constrained generator
        generator = generate.regex(
            self.model,
            r"SELECT\s+.*?(?:FROM\s+\w+.*?)?(?:WHERE\s+.*?)?(?:GROUP\s+BY\s+.*?)?(?:ORDER\s+BY\s+.*?)?(?:LIMIT\s+\d+)?;?",
            max_tokens=max_tokens,
            **kwargs
        )
        
        # Generate with constraints
        result = generator(prompt)
        return result.strip()
    
    def validate_sql(self, sql: str) -> bool:
        """
        Validate SQL syntax (basic validation)
        
        Args:
            sql: SQL query to validate
        
        Returns:
            True if valid, False otherwise
        """
        sql = sql.strip().upper()
        
        # Basic validation patterns
        required_patterns = [
            r"SELECT\s+",  # Must start with SELECT
            r"FROM\s+\w+",  # Must have FROM clause
        ]
        
        for pattern in required_patterns:
            if not re.search(pattern, sql):
                return False
        
        # Check for balanced parentheses
        if sql.count("(") != sql.count(")"):
            return False
        
        return True


def create_grammar_constraint(model_path: str, device: str = "cuda"):
    """
    Create a grammar constraint instance
    
    Args:
        model_path: Path to the model
        device: Device to run on
    
    Returns:
        SQLGrammarConstraint instance
    """
    # Load model with Outlines
    model = Transformers(model_path, device=device)
    return SQLGrammarConstraint(model)

