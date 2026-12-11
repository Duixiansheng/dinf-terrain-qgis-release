def classFactory(iface):
    from .provider import DinfPlugin
    return DinfPlugin(iface)
