# Documentation

This directory should contain your system documentation including but not limited to:

## Required Diagrams

1. **architecture_diagram.png** - System architecture diagram showing:
   - Component interactions
   - Data flow through the RAG pipeline
   - Database relationships
   - API structure

2. **erd_diagram.png** - Entity Relationship Diagram showing:
   - Database schema
   - Table relationships
   - Key fields and data types
   - Indexes and constraints

The diagrams should be clear and readable, demonstrating your understanding of system architecture and database design.

## Architecture Diagram

Let's First discuss the architecture diagram. 
Following diagram give us the life cycle of a query asked by end user.

![Architecture](imgs/arch_rag.png)

## Entities:

1. Conversation/Context
2. Messages
3. Documents
4. Chunks
5. Metadata (For future to get exact citation in the result)

## ERD 

Following is the database diagram.
![Database](imgs/database.png)

## Sample Queries Used for testing

### Basic Information Queries

1. "What is the Master Services Agreement between Docsum and Google?"
2. "When was the original MSA signed?"
3. "What are the company addresses for Docsum and Google?"
4. "What services does Docsum provide to Google?"
5. "What is the effective date of the Mutual NDA?"

### Amendment & Changes Queries

1. "What amendments have been made to the Master Services Agreement?"
2. "What changes were made in the March 1, 2024 amendment?"
3. "What was revised in the July 15, 2024 amendment?"
4. "What modifications were made in the December 1, 2024 amendment?"
5. "How many times has the MSA been amended?"

### Financial & Pricing Queries

1. "What are the subscription fees mentioned in the amendments?"
2. "What pricing changes were made to the MSA?"
3. "What are the payment terms in the Order Form?"
4. "What is the total contract value?"

### Search & Discovery Queries

1. "Find all mentions of subscription fees"
2. "Show me all effective dates in the documents"
3. "What are all the service descriptions?"
4. "Find all references to confidential information"
5. "Show me all amendment dates and their purposes"

### Complex Analytical Queries

1. "Summarize the evolution of the Docsum-Google relationship"
2. "What are the key business terms across all documents?"
3. "How has the scope of services changed over time?"
4. "What are the most important legal obligations for both parties?"
5. "What would happen if Google wanted to terminate the agreement?"

## Future enhancements

1. Test with different llm models.
2. Test with different chuncks overlap window to reduce the loss of context.
3. For now supporting conversation context upto last 20 messages. we can adjust it according to the context window llm support.
