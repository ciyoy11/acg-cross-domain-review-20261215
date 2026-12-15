"""Bounded recovery for empty provider replies; all attempts are recorded."""
import copy
import time
import uuid


def complete(kwargs, provider, record, *, empty_retries=0):
    request=copy.deepcopy(kwargs)
    request_id=uuid.uuid4().hex
    for attempt in range(empty_retries+1):
        started=time.perf_counter()
        row=dict(requested_model=request.get('model'),request_id=request_id,empty_recovery_attempt=attempt)
        try:
            response=provider(**request)
            usage=response.get('usage')
            row.update(status='received',returned_model=response.get('model'),
                       usage=usage.model_dump() if hasattr(usage,'model_dump') else usage,
                       usage_unknown=usage is None)
            choices=response.get('choices') or []
            message=choices[0].get('message',{}) if choices else {}
            content=message.get('content')
            has_content=bool(content.strip()) if isinstance(content,str) else bool(content)
            empty=not has_content and not message.get('tool_calls') and not message.get('refusal')
            row['empty_message']=empty
        except Exception as error:
            row.update(status='failed',error_type=type(error).__name__,usage_unknown=True)
            raise
        finally:
            row['seconds']=time.perf_counter()-started
            record(row)
        if not empty or attempt==empty_retries:
            return response
        # No action or user event has been delivered from this empty response.
        # Keep all actual task messages and output budgets; add transport feedback.
        messages=request.get('messages',[])
        feedback='Transport recovery: the previous response had no final content or tool call. Return a concise complete final message or a valid tool call within the existing output budget.'
        if messages and messages[0].get('role')=='system':
            messages[0]['content']=str(messages[0].get('content',''))+'\n'+feedback
        else:
            messages.insert(0,dict(role='system',content=feedback))
        request['messages']=messages
