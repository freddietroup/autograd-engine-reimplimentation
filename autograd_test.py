import pytest
import math
import autograd 

# Tests written by llm (deepseek)

def test_add():
    a, b = autograd.Value(2), autograd.Value(3)
    c = a + b
    c.backward()
    assert a.grad == 1.0 and b.grad == 1.0

def test_add_constant():
    a = autograd.Value(2)
    c = a + 3
    c.backward()
    assert a.grad == 1.0

def test_radd():
    a = autograd.Value(3)
    c = 2 + a
    c.backward()
    assert a.grad == 1.0

def test_sub():
    a, b = autograd.Value(5), autograd.Value(3)
    c = a - b
    c.backward()
    assert a.grad == 1.0 and b.grad == -1.0

def test_sub_constant():
    a = autograd.Value(5)
    c = a - 3
    c.backward()
    assert a.grad == 1.0

def test_rsub():
    a = autograd.Value(5)
    c = 10 - a
    c.backward()
    assert a.grad == -1.0

def test_neg():
    a = autograd.Value(7)
    b = -a
    b.backward()
    assert a.grad == -1.0

def test_mul():
    a, b = autograd.Value(4), autograd.Value(5)
    c = a * b
    c.backward()
    assert a.grad == 5.0 and b.grad == 4.0

def test_mul_constant():
    a = autograd.Value(4)
    c = a * 3
    c.backward()
    assert a.grad == 3.0

def test_rmul():
    a = autograd.Value(4)
    c = 3 * a
    c.backward()
    assert a.grad == 3.0

def test_div():
    a, b = autograd.Value(10), autograd.Value(2)
    c = a / b
    c.backward()
    assert a.grad == 0.5 and b.grad == -2.5

def test_div_constant():
    a = autograd.Value(10)
    c = a / 2
    c.backward()
    assert a.grad == 0.5

def test_rdiv():
    a = autograd.Value(2)
    c = 6 / a
    c.backward()
    assert a.grad == -1.5

def test_pow_both_values():
    a, b = autograd.Value(3), autograd.Value(2)
    c = a ** b
    c.backward()
    assert a.grad == 6.0
    assert abs(b.grad - math.log(3) * 9) < 1e-9

def test_pow_base_value_exp_constant():
    a = autograd.Value(3)
    c = a ** 2
    c.backward()
    assert a.grad == 6.0

def test_pow_base_constant_exp_value():
    # __rpow__ is not implemented; expect AttributeError or TypeError
    a = autograd.Value(2)
    with pytest.raises(TypeError):
        c = 3 ** a

def test_pow_base_zero_positive_exp():
    a, b = autograd.Value(0), autograd.Value(3)
    c = a ** b
    c.backward()
    # Only gradient for base is set (0), exponent gets no grad
    assert a.grad == 0.0 and b.grad == 0.0

def test_pow_base_zero_exp_one():
    a = autograd.Value(0)
    b = autograd.Value(1)
    c = a ** b
    c.backward()
    # derivative of x^1 at x=0 is 1
    assert a.grad == 1.0
    assert b.grad == 0.0  # no grad for exp because base=0 omitted

def test_pow_base_zero_exp_zero():
    a, b = autograd.Value(0), autograd.Value(0)
    with pytest.raises(ValueError, match="0\\*\\*0 is undefined"):
        c = a ** b

def test_pow_base_zero_negative_exp():
    a, b = autograd.Value(0), autograd.Value(-1)
    with pytest.raises(ZeroDivisionError):
        c = a ** b

def test_pow_base_negative():
    a, b = autograd.Value(-2), autograd.Value(3)
    with pytest.raises(ValueError, match="base must not be less than 0"):
        c = a ** b

def test_chain_rule():
    a, b, c = autograd.Value(2), autograd.Value(3), autograd.Value(4)
    z = (a + b) * c
    z.backward()
    assert a.grad == 4.0 and b.grad == 4.0 and c.grad == 5.0

def test_shared_variable_simple():
    a = autograd.Value(2)
    z = a * a
    z.backward()
    assert a.grad == 4.0

def test_shared_with_intermediate():
    a, b = autograd.Value(2), autograd.Value(3)
    c = a + b
    d = a * c
    d.backward()
    assert a.grad == 7.0 and b.grad == 2.0

def test_shared_across_branches():
    a = autograd.Value(2)
    b = a + 1
    c = a * 3
    d = b + c
    d.backward()
    # ∂d/∂a = ∂(a+1)/∂a + ∂(3a)/∂a = 1 + 3 = 4
    assert a.grad == 4.0

def test_grad_accumulation_no_factor():
    a = autograd.Value(2)
    c = a * 3
    c.backward()
    c.backward()
    assert a.grad == 6.0

def test_grad_accumulation_with_factor():
    a = autograd.Value(2)
    c = a * 3
    c.backward(factor=2.0)
    c.backward(factor=3.0)
    # total grad = 3*2 + 3*3 = 6 + 9 = 15
    assert a.grad == 15.0

def test_backward_factor_once():
    a, b = autograd.Value(2), autograd.Value(3)
    c = a + b
    c.backward(factor=2.0)
    assert a.grad == b.grad == 2.0

def test_division_by_zero():
    a, b = autograd.Value(5), autograd.Value(0)
    with pytest.raises(ZeroDivisionError):
        c = a / b

def test_complex_expression():
    a, b = autograd.Value(2), autograd.Value(3)
    c, d = autograd.Value(5), autograd.Value(1)
    e = autograd.Value(2)
    f = (a + b) * (c - d) / e
    f.backward()
    assert a.grad == 2.0
    assert b.grad == 2.0
    assert c.grad == 2.5
    assert d.grad == -2.5
    assert e.grad == -5.0

def test_zero_add():
    a, b = autograd.Value(5), autograd.Value(0)
    c = a + b
    c.backward()
    assert a.grad == 1.0 and b.grad == 1.0

def test_zero_mul():
    a, b = autograd.Value(5), autograd.Value(0)
    c = a * b
    c.backward()
    assert a.grad == 0.0 and b.grad == 5.0

def test_negative_sub():
    a, b = autograd.Value(5), autograd.Value(-3)
    c = a - b
    c.backward()
    assert a.grad == 1.0 and b.grad == -1.0

def test_negative_div():
    a, b = autograd.Value(-10), autograd.Value(2)
    c = a / b
    c.backward()
    assert a.grad == 0.5 and b.grad == 2.5

def test_repr():
    v = autograd.Value(3.5)
    assert repr(v) == "Value(data = 3.5, grad = 0)"
    v.grad = 2.0
    assert repr(v) == "Value(data = 3.5, grad = 2.0)"