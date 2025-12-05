"""
Example usage of SQL-Llama Agent
"""

from inference.inference_engine import SQLInferenceEngine
from inference.sql_agent import SQLAgent


def example_basic_inference():
    """Example: Basic SQL generation without database connection"""
    print("=" * 50)
    print("Example 1: Basic SQL Generation")
    print("=" * 50)
    
    # Initialize inference engine
    engine = SQLInferenceEngine(
        model_path="models/sql-llama-qlora",
        use_grammar_constraints=True
    )
    
    # Generate SQL from natural language
    question = "Find all customers who placed orders in the last month"
    schema = """
    Table: customers
      - customer_id (INTEGER)
      - name (VARCHAR)
      - email (VARCHAR)
    
    Table: orders
      - order_id (INTEGER)
      - customer_id (INTEGER)
      - order_date (DATE)
      - total_amount (DECIMAL)
    """
    
    sql = engine.generate_sql(question, schema=schema)
    print(f"\nQuestion: {question}")
    print(f"Generated SQL:\n{sql}\n")


def example_with_database():
    """Example: SQL generation and execution with database"""
    print("=" * 50)
    print("Example 2: SQL Generation with Database Execution")
    print("=" * 50)
    
    # Database URL (update with your database)
    database_url = "postgresql://user:password@localhost:5432/mydb"
    
    # Initialize SQL agent
    agent = SQLAgent(
        model_path="models/sql-llama-qlora",
        database_url=database_url,
        use_grammar_constraints=True
    )
    
    # Execute natural language query
    question = "Show me the top 10 products by sales revenue"
    result = agent.run(question)
    
    print(f"\nQuestion: {question}")
    if result["success"]:
        print(f"Result: {result['result']}")
    else:
        print(f"Error: {result['error']}")


def example_grammar_validation():
    """Example: Validate generated SQL"""
    print("=" * 50)
    print("Example 3: SQL Grammar Validation")
    print("=" * 50)
    
    engine = SQLInferenceEngine(
        model_path="models/sql-llama-qlora",
        use_grammar_constraints=True
    )
    
    # Generate SQL
    question = "Count the number of orders per customer"
    sql = engine.generate_sql(question)
    
    # Validate
    is_valid = engine.validate_sql(sql)
    
    print(f"\nQuestion: {question}")
    print(f"Generated SQL: {sql}")
    print(f"Valid SQL: {is_valid}\n")


if __name__ == "__main__":
    print("\nSQL-Llama Agent Examples\n")
    
    # Note: These examples require a trained model
    # Uncomment to run after training:
    
    # example_basic_inference()
    # example_with_database()
    # example_grammar_validation()
    
    print("To run examples:")
    print("1. First train the model: python training/train_qlora.py")
    print("2. Then uncomment the example functions above")
    print("3. Update database URLs with your connection details")

