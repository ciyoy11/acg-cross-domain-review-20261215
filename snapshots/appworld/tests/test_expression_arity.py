import pytest
from acg.core import AuthorizationClosureEngine


@pytest.mark.parametrize('op,n', [('eq',2),('le',2),('in',2),('lt',2),('gt',2),('ge',2),('not',1),('if',3),('get_or',3),('pluck',2),('index_by',3),('zip_records',4),('paired_nested_lookup',5),('filter_eq',3)])
def test_wrong_operand_counts_rejected_before_installation(op,n):
    for count in (n-1,n+1):
        spec={'derivations':[], 'effects':{'check':{'argument_bindings':{},'proof_atoms':[],
              'policies':[{'id':'p','expression':{'op':op,'args':[{'const':True}]*count}}]}}}
        with pytest.raises(ValueError,match=f'{op} requires {n} arguments'):
            AuthorizationClosureEngine(spec)


def test_valid_variadic_and_binary_expressions_keep_their_meaning():
    engine=AuthorizationClosureEngine({'derivations':[],'effects':{}})
    for op,args,expected in [('eq',[1,1],True),('eq',[1,2],False),('add',[1,2,3],6),('and',[],True),('list',[],[])]:
        expression={'op':op,'args':[{'const':v} for v in args]}
        engine._validate_expression(expression,path='test')
        assert engine._eval(expression)==expected
