"""Small host-side routing policy; no API, model, cache or reply generation."""
import re
MEMORY_ROUTE_RELEVANCE = 0.3

def fast_route(payload):
    """Reuse the governed local semantic retrieval already performed this turn.

    Prefer recall: a permitted semantic cue is sufficient to request Planner.
    Rules only supplement retrieval for role/gesture requests and memory outage.
    This is a routing heuristic, not an intent reasoning model.
    """
    text = str(payload['trigger'].get('text','')).lower()
    if payload.get('native_guard'):
        return True, 'blocked_native_reply'
    memory = payload.get('memory_context', {})
    if any(cue.get('query_relevance',1.)>=MEMORY_ROUTE_RELEVANCE for cue in memory.get('cues',[])):
        return True, 'semantic_memory_hit'
    previous=payload.get('previous_decision') or {}
    if (previous.get('dialogue_context') or {}).get('intent')=='response' and re.search(r'那|为什么|怎么办|呢|why|then|what about',text):
        return True, 'followup_to_planner_reply'
    if re.search(r'记住|记一下|记下来|记录|记得|还记|提醒|忘了|喜欢|偏好|建议|推荐|喝点|吃点|打招呼|挥手|点头|摇头|伸手|倾听|你在听|对不对|是不是|好不好|喜不喜欢|remember|remind|prefer|recommend|wave|nod|agree|do you like', text):
        return True, 'role_memory_or_semantic_action'
    if re.search(r'[?？]|什么|怎么|为何|为什么|多少|哪里|哪[一杯个种]|能否|可以吗|能不能|帮我|请你|请给|给我|告诉我|解释|介绍|what|why|how|could you|can you', text):
        return True, 'explicit_user_request'
    if payload['trigger'].get('type') in {'silence','periodic_silence'}:
        return True, 'proactive_opportunity'
    return False, 'no_local_intervention_evidence'


def direct_retrieval_query(trigger, dialogue_delta, latest_user=None):
    """Retrieve from user meaning without an extra remote query-generation call.

    Domain words broaden recall of positive and negative preferences; they are
    search terms, never evidence or a generated answer. Native sampled text is
    intentionally excluded so an off-topic response cannot steer retrieval.
    """
    text = str(trigger.get('text') or (latest_user or {}).get('text') or '').strip()
    recent = [str(e.get('text','')) for e in dialogue_delta
              if e.get('speaker') == 'user' and e.get('status') == 'final']
    if not text:
        text = '\n'.join(recent[-3:])
    # Short follow-ups need their antecedent, while explicit new questions must
    # not inherit an unrelated older search domain.
    if len(text) < 20 and re.search(r'^(?:那|这个|那个|它|为什么|然后|还|再|what about|then)',text,re.I):
        prior = [t for t in recent if t and t != text][-2:]
        text = '\n'.join(prior + [text])
    domains=[]
    if re.search(r'饮|喝|茶|咖啡|果汁|drink|beverage|tea|coffee',text,re.I):
        domains.append('饮料饮品偏好 喜欢的茶咖啡果汁 不喜欢和避免的饮料' if re.search(r'[\u4e00-\u9fff]', text) else 'drink preferences tea coffee juice dislikes and restrictions')
    if re.search(r'吃|食|餐|蛋糕|零食|food|eat|meal',text,re.I):
        domains.append('食物饮食偏好 喜欢和不喜欢的食品 忌口' if re.search(r'[\u4e00-\u9fff]', text) else 'food preferences likes dislikes and dietary restrictions')
    if re.search(r'不喜欢|讨厌|害怕|怕什么|avoid|dislike|afraid',text,re.I):
        domains.append('不喜欢 讨厌 害怕 规避对象和负向偏好' if re.search(r'[\u4e00-\u9fff]', text) else 'dislikes fears and things to avoid')
    return '\n'.join([text,*domains])[-2000:]
