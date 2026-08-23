import math

class Value():
  def __init__(self, data, parent_grads = None):
    self.data = data
    self.parent_grads = [] if parent_grads == None else parent_grads
    self.grad = 0

  def backward(self, factor = 1):
    self.grad += factor
    for p, g in self.parent_grads:
      local_grad = g * factor
      p.backward(local_grad)

  def __add__(self, other):
    if not isinstance(other, Value):
      other = Value(other)
    return Value(self.data + other.data, [[self, 1], [other, 1]])
  
  def __radd__(self, other):
    return self.__add__(other)
  
  def __neg__(self):
    return Value(-self.data, [[self, -1.0]])
  
  def __sub__(self, other):
    return self + -other

  def __rsub__(self, other):
    return -self+other

  def __mul__(self,other):
    if not isinstance(other, Value):
      other = Value(other)
    return Value(self.data * other.data, [[self, other.data], [other, self.data]])
  
  def __rmul__(self, other):
    return self.__mul__(other)
  
  def __pow__(self, other):
    if not isinstance(other, Value):
      other = Value(other)
    
    if self.data < 0:
        raise ValueError("base must not be less than 0")
    if self.data == 0 and other.data == 0:
        raise ValueError("0**0 is undefined")
    
    self_grad = other.data * (self.data ** (other.data - 1))
    if self.data == 0:
      return(Value(self.data ** other.data, [[self, self_grad]]))
    other_grad = math.log(self.data) * (self.data ** other.data)
    return(Value(self.data ** other.data, [[self, self_grad], [other, other_grad]]))
  
  def __truediv__(self, other):
    if not isinstance(other, Value):
      other = Value(other)
    return self * (other ** -1)
  
  def __rtruediv__(self, other):
    return Value(other) / self
    
  def __repr__(self):
    return f"Value(data = {self.data}, grad = {self.grad})"