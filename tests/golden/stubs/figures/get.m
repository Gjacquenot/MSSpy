function out = get(handle, name)
out = [];
if nargin > 1 && strcmp(name, 'ScreenSize'), out = [1 1 1920 1080]; end
if nargin > 1 && strcmp(name, 'Position'), out = [0.1 0.1 0.8 0.8]; end
end
