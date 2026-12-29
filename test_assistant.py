import unittest
from unittest.mock import patch, MagicMock
from langchain_core.messages import AIMessage
from app.assistant import MemoryBuffer, answer

class AssistantTests(unittest.TestCase):
    def test_memory_isolation(self):
        m = MemoryBuffer(4)
        m.add('a', 'hello', 'hi')
        self.assertEqual(len(m.get('a')), 2)
        self.assertEqual(m.get('b'), [])
        m.clear('a')
        self.assertEqual(m.get('a'), [])

    def test_memory_bound(self):
        m = MemoryBuffer(4)
        for i in range(5):
            m.add('a', str(i), 'reply')
        self.assertEqual(len(m.get('a')), 4)

    @patch('app.assistant.get_llm')
    def test_chat_without_network(self, get_llm):
        get_llm.return_value.invoke.return_value = AIMessage(content='Hello!')
        result = answer('Hi', 'test-session')
        self.assertEqual(result['answer'], 'Hello!')
        self.assertEqual(result['tools_used'], [])

if __name__ == '__main__':
    unittest.main()
